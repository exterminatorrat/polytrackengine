import Foundation
import CoreGraphics
import ApplicationServices

// Native macOS global-hotkey TAS keyboard player for PolyTrack replays.
// Build: swiftc -O scripts/tas_hotkey.swift -o scripts/tas_hotkey
// Run:   ./scripts/tas_hotkey [--run site/data/runs/summer1_wr_21.904s.json] [--hotkey _++ | ctrl+shift+= | option+=] [--keys arrows | wasd] [--no-restart] [--restart-delay-ms 80]

struct RunFile: Decodable {
    let id: String
    let track: String?
    let toggles: Toggles
    struct Toggles: Decodable {
        let up: [Int]?
        let right: [Int]?
        let down: [Int]?
        let left: [Int]?
        let reset: [Int]?
    }
}

struct KeyEvent {
    let timeMs: Int
    let keyCode: CGKeyCode
    let isDown: Bool
    let label: String
}

// macOS virtual key codes (ANSI US)
let kKeyUp: CGKeyCode     = 126
let kKeyDown: CGKeyCode   = 125
let kKeyLeft: CGKeyCode   = 123
let kKeyRight: CGKeyCode  = 124
let kKeyW: CGKeyCode      = 13
let kKeyS: CGKeyCode      = 1
let kKeyA: CGKeyCode      = 0
let kKeyD: CGKeyCode      = 2
let kKeyR: CGKeyCode      = 15
let kKeyMinus: CGKeyCode  = 27  // '-' / '_'
let kKeyEqual: CGKeyCode  = 24  // '=' / '+'
let kKeyEsc: CGKeyCode    = 53

let keyNameToCode: [String: CGKeyCode] = [
    "-": 27, "_": 27, "minus": 27,
    "=": 24, "+": 24, "equal": 24, "plus": 24,
    "p": 35, "t": 17, "g": 5, "k": 40, "l": 37, "space": 49,
    "f1": 122, "f2": 120, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
    "0": 29, "1": 18, "2": 19, "3": 20, "4": 21, "5": 23, "6": 22, "7": 26, "8": 28, "9": 25,
]

enum TriggerSpec {
    case chord(keyCode: CGKeyCode, mods: CGEventFlags, desc: String)
    case sequence(first: CGKeyCode, second: CGKeyCode, requireShift: Bool, desc: String)
}

func parseTrigger(_ spec: String) -> TriggerSpec {
    let s = spec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if s == "_++" || s == "_+" || s == "_ + +" {
        return .sequence(first: kKeyMinus, second: kKeyEqual, requireShift: true, desc: "Shift + '-' (_) then Shift + '=' (+)")
    }
    if s == "-+=" || s == "-=" {
        return .sequence(first: kKeyMinus, second: kKeyEqual, requireShift: false, desc: "'-' then '='")
    }
    // Modifier chord like "ctrl+shift+=" or "option+=" or "cmd+shift+p"
    let parts = s.split(separator: "+").map { String($0).trimmingCharacters(in: .whitespaces) }
    var mods: CGEventFlags = []
    var keyCode: CGKeyCode = kKeyEqual
    var keyStr = "="
    for p in parts {
        switch p {
        case "ctrl", "control": mods.insert(.maskControl)
        case "opt", "option", "alt": mods.insert(.maskAlternate)
        case "cmd", "command", "meta": mods.insert(.maskCommand)
        case "shift": mods.insert(.maskShift)
        case "": // trailing '+' from e.g. "ctrl+shift++"
            keyCode = kKeyEqual; keyStr = "+"
        default:
            if let code = keyNameToCode[p] {
                keyCode = code; keyStr = p
            }
        }
    }
    if mods.isEmpty { mods = [.maskControl, .maskAlternate] }
    return .chord(keyCode: keyCode, mods: mods, desc: "\(spec) (key '\(keyStr)')")
}

// Parse CLI args
var runPath = "site/data/runs/summer1_wr_21.904s.json"
var hotkeyStr = "_++"
var useWASD = false
var autoRestart = true
var restartDelayMs = 80

var i = 1
let args = CommandLine.arguments
while i < args.count {
    switch args[i] {
    case "--run", "-r":
        i += 1; if i < args.count { runPath = args[i] }
    case "--hotkey", "-k":
        i += 1; if i < args.count { hotkeyStr = args[i] }
    case "--keys":
        i += 1; if i < args.count { useWASD = (args[i].lowercased() == "wasd") }
    case "--no-restart":
        autoRestart = false
    case "--restart-delay-ms":
        i += 1; if i < args.count { restartDelayMs = Int(args[i]) ?? 80 }
    case "-h", "--help":
        print("""
        PolyTrack macOS TAS Hotkey Player
        Usage: ./scripts/tas_hotkey [options]
          --run <json>             Path to decoded run JSON (default: site/data/runs/summer1_wr_21.904s.json)
          --hotkey <spec>          Trigger shortcut (default: _++  i.e. press '_' then '+' within 600ms;
                                   or chord like ctrl+shift+=, option+=, cmd+shift+p)
          --keys <arrows|wasd>     Key set to send to PolyTrack (default: arrows)
          --no-restart             Do not auto-press R before starting frame 0
          --restart-delay-ms <ms>  Delay after pressing R before frame 0 (default: 80)
          Esc                      Abort playback immediately and release all keys
        """)
        exit(0)
    default:
        break
    }
    i += 1
}

guard let jsonData = try? Data(contentsOf: URL(fileURLWithPath: runPath)),
      let run = try? JSONDecoder().decode(RunFile.self, from: jsonData) else {
    fputs("Error: could not read/decode run JSON at \(runPath)\n", stderr)
    exit(1)
}

let upCode = useWASD ? kKeyW : kKeyUp
let downCode = useWASD ? kKeyS : kKeyDown
let leftCode = useWASD ? kKeyA : kKeyLeft
let rightCode = useWASD ? kKeyD : kKeyRight
let activeKeyCodes: [CGKeyCode] = [upCode, downCode, leftCode, rightCode]

var events: [KeyEvent] = []
var maxMs = 0

func addChannel(_ arr: [Int]?, _ code: CGKeyCode, _ name: String) {
    guard let arr = arr else { return }
    for (idx, t) in arr.enumerated() {
        let isDown = (idx % 2 == 0)
        events.append(KeyEvent(timeMs: t, keyCode: code, isDown: isDown, label: name))
        if t > maxMs { maxMs = t }
    }
}

addChannel(run.toggles.up, upCode, "UP")
addChannel(run.toggles.right, rightCode, "RIGHT")
addChannel(run.toggles.down, downCode, "DOWN")
addChannel(run.toggles.left, leftCode, "LEFT")
addChannel(run.toggles.reset, kKeyR, "RESET")

events.sort { a, b in
    if a.timeMs != b.timeMs { return a.timeMs < b.timeMs }
    // Release before press on same ms
    return !a.isDown && b.isDown
}
let totalDurationMs = max(maxMs + 250, 22100)

final class Player {
    static let lock = NSLock()
    static var isPlaying = false
    static var abortRequested = false
    static let eventSource = CGEventSource(stateID: .hidSystemState)
    static var events: [KeyEvent] = []
    static var activeKeyCodes: [CGKeyCode] = []
    static var runId = ""
    static var maxMs = 0
    static var totalDurationMs = 22100
    static var autoRestart = true
    static var restartDelayMs = 80
    static var trigger: TriggerSpec = .sequence(first: kKeyMinus, second: kKeyEqual, requireShift: true, desc: "")
    static var lastFirstKeyNs: UInt64 = 0

    static func postKey(_ code: CGKeyCode, down: Bool) {
        if let ev = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: down) {
            ev.flags = []
            ev.post(tap: .cghidEventTap)
        }
    }

    static func releaseAllKeys() {
        for code in activeKeyCodes {
            postKey(code, down: false)
        }
    }

    static func waitUntilNs(_ targetNs: UInt64) -> Bool {
        while true {
            lock.lock()
            let shouldAbort = abortRequested
            lock.unlock()
            if shouldAbort { return false }

            let now = DispatchTime.now().uptimeNanoseconds
            if now >= targetNs { return true }
            let remNs = targetNs - now
            if remNs > 2_000_000 {
                usleep(UInt32((remNs - 1_500_000) / 1000))
            }
        }
    }

    static func startPlayback() {
        lock.lock()
        if isPlaying { lock.unlock(); return }
        isPlaying = true
        abortRequested = false
        lock.unlock()

        DispatchQueue.global(qos: .userInteractive).async {
            print("\n>>> PLAYING \(runId) (\(events.count) key events, ~\(String(format: "%.3f", Double(maxMs)/1000.0))s) — press ESC to abort!")
            fflush(stdout)

            usleep(120_000)
            releaseAllKeys()

            if autoRestart {
                postKey(kKeyR, down: true)
                usleep(25_000)
                postKey(kKeyR, down: false)
                if restartDelayMs > 0 {
                    usleep(UInt32(restartDelayMs * 1000))
                }
            }

            let t0 = DispatchTime.now().uptimeNanoseconds
            var aborted = false

            for ev in events {
                let targetNs = t0 &+ UInt64(ev.timeMs) &* 1_000_000
                if !waitUntilNs(targetNs) {
                    aborted = true
                    break
                }
                postKey(ev.keyCode, down: ev.isDown)
            }

            if !aborted {
                let endNs = t0 &+ UInt64(totalDurationMs) &* 1_000_000
                _ = waitUntilNs(endNs)
            }

            releaseAllKeys()
            lock.lock()
            isPlaying = false
            abortRequested = false
            lock.unlock()

            print(aborted ? ">>> ABORTED (all keys released)." : ">>> DONE (all keys released). Ready for next trigger.")
            fflush(stdout)
        }
    }
}

Player.events = events
Player.activeKeyCodes = activeKeyCodes
Player.runId = run.id
Player.maxMs = maxMs
Player.totalDurationMs = totalDurationMs
Player.autoRestart = autoRestart
Player.restartDelayMs = restartDelayMs
Player.trigger = parseTrigger(hotkeyStr)

signal(SIGINT) { _ in
    Player.releaseAllKeys()
    fputs("\nExiting (all keys released).\n", stderr)
    exit(0)
}

let trusted = AXIsProcessTrusted()
if !trusted {
    print("""
    ⚠️  macOS Accessibility permission is NOT granted yet for this terminal!
    Please grant access in:
      System Settings → Privacy & Security → Accessibility → enable your Terminal app
    (Then restart this tool.)
    """)
    let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
    _ = AXIsProcessTrustedWithOptions(opts)
}

let callback: CGEventTapCallBack = { _, type, event, _ in
    if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
        return Unmanaged.passUnretained(event)
    }
    guard type == .keyDown else { return Unmanaged.passUnretained(event) }

    let keyCode = CGKeyCode(event.getIntegerValueField(.keyboardEventKeycode))
    let flags = event.flags

    if keyCode == kKeyEsc {
        Player.lock.lock()
        if Player.isPlaying { Player.abortRequested = true }
        Player.lock.unlock()
        return Unmanaged.passUnretained(event)
    }

    switch Player.trigger {
    case let .chord(code, mods, _):
        let mask: CGEventFlags = [.maskControl, .maskAlternate, .maskCommand, .maskShift]
        if keyCode == code && flags.intersection(mask) == mods {
            Player.startPlayback()
        }
    case let .sequence(first, second, reqShift, _):
        let shiftOk = !reqShift || flags.contains(.maskShift)
        let now = DispatchTime.now().uptimeNanoseconds
        if keyCode == first && shiftOk {
            Player.lastFirstKeyNs = now
        } else if keyCode == second && shiftOk && Player.lastFirstKeyNs > 0 && (now - Player.lastFirstKeyNs) < 700_000_000 {
            Player.lastFirstKeyNs = 0
            Player.startPlayback()
        }
    }

    return Unmanaged.passUnretained(event)
}

let eventMask = (1 << CGEventType.keyDown.rawValue)
guard let tap = CGEvent.tapCreate(
    tap: .cgSessionEventTap,
    place: .headInsertEventTap,
    options: .listenOnly,
    eventsOfInterest: CGEventMask(eventMask),
    callback: callback,
    userInfo: nil
) else {
    fputs("Error: Could not create global keyboard event tap.\nGrant Accessibility permission to your Terminal in System Settings → Privacy & Security → Accessibility, then re-run.\n", stderr)
    exit(1)
}

let runLoopSource = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
CFRunLoopAddSource(CFRunLoopGetCurrent(), runLoopSource, .commonModes)
CGEvent.tapEnable(tap: tap, enable: true)

let triggerDesc: String
switch Player.trigger {
case let .chord(_, _, d): triggerDesc = d
case let .sequence(_, _, _, d): triggerDesc = d
}

print("""
=== PolyTrack macOS TAS Hotkey Player READY ===
  Run:      \(run.id) (\(events.count) key events, ~\(String(format: "%.3f", Double(maxMs)/1000.0))s)
  Keys:     \(useWASD ? "WASD" : "Arrow keys")\(autoRestart ? " (auto-restarts with R + \(restartDelayMs)ms delay)" : " (no auto-restart)")
  Trigger:  \(triggerDesc)
  Abort:    ESC (immediately stops & releases all keys)
  Quit:     Ctrl+C in this terminal
Click into PolyTrack on Summer 1 and press your trigger shortcut!
""")
fflush(stdout)

CFRunLoopRun()
