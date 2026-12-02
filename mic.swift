// The microphone recorder behind ollama-web's voice input (voice.py builds it into an app once).
//
// It runs as an app of its own, started with `open`, so macOS asks for the microphone for it. A program
// started in a terminal counts as the terminal app, and Emacs.app can't be given the microphone: it has no
// NSMicrophoneUsageDescription, and its hardened runtime lacks the audio-input entitlement.
//
//   open -n -g -a "ollama-web Mic.app"
//
// Its job is a JSON file in the jobs folder beside the app ({"dir": DIR, "pid": PID, "file": AUDIO_FILE}), since
// `open` doesn't pass arguments or environment variables to an app started from a sandboxed program. It takes a
// job no other copy of it has taken (by moving the file into DIR). ollama-web deletes the jobs of chats that
// ended before an app took them.
//
// Writes DIR/voice.raw (16 kHz mono 16-bit PCM) and DIR/status, a line replaced as it goes:
//   asking | recording SECONDS LEVEL | done | denied | error TEXT
// LEVEL is the loudness of the last moment of sound (RMS, 0 to 1). It stops when DIR/stop appears, when process
// PID (the chat) has ended, or after maxSeconds. "file" (optional): read that audio file instead of the
// microphone, as fast as a microphone would give it (for tests).

import AppKit
import AVFoundation
import Foundation

let maxSeconds = 600.0

struct Job: Decodable {
    let dir: String
    let pid: Int32
    let file: String?
}

func takeJob() -> Job? {
    let jobs = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("jobs")
    let names = (try? FileManager.default.contentsOfDirectory(atPath: jobs.path)) ?? []
    for name in names.filter({ $0.hasSuffix(".json") }).sorted() {
        let path = jobs.appendingPathComponent(name).path
        guard let data = FileManager.default.contents(atPath: path),
              let job = try? JSONDecoder().decode(Job.self, from: data) else { continue }
        if rename(path, URL(fileURLWithPath: job.dir).appendingPathComponent("job.json").path) == 0 {
            return job  // taken: no other copy can rename it now
        }
    }
    return nil
}

guard let job = takeJob() else {
    FileHandle.standardError.write("no job for the microphone in the jobs folder\n".data(using: .utf8)!)
    exit(2)
}
let parent = job.pid
let dir = URL(fileURLWithPath: job.dir, isDirectory: true)
let audioFile = job.file.map { URL(fileURLWithPath: $0) }
let stopPath = dir.appendingPathComponent("stop").path
let rawPath = dir.appendingPathComponent("voice.raw").path

func status(_ line: String) {
    try? (line + "\n").write(to: dir.appendingPathComponent("status"), atomically: true, encoding: .utf8)
}

guard FileManager.default.createFile(atPath: rawPath, contents: nil), let out = FileHandle(forWritingAtPath: rawPath)
else {
    status("error can't write \(rawPath)")
    exit(1)
}

let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
let lock = NSLock()
var converter: AVAudioConverter?
var frames = 0  // written to voice.raw
var level: Float = 0
var recording = false
var stopping = false

// Converts a buffer of the microphone's (or file's) format to 16 kHz mono and appends it to voice.raw.
func write(_ buffer: AVAudioPCMBuffer) {
    lock.lock()
    defer { lock.unlock() }
    if stopping { return }
    if converter == nil {
        converter = AVAudioConverter(from: buffer.format, to: target)
        converter?.downmix = true  // a microphone with more than one channel
    }
    let capacity = AVAudioFrameCount(Double(buffer.frameLength) * target.sampleRate / buffer.format.sampleRate) + 64
    guard let conv = converter, let converted = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else {
        return
    }
    var given = false
    var error: NSError?
    conv.convert(to: converted, error: &error) { _, inputStatus in
        if given {
            inputStatus.pointee = .noDataNow  // more comes with the next buffer
            return nil
        }
        given = true
        inputStatus.pointee = .haveData
        return buffer
    }
    let n = Int(converted.frameLength)
    guard n > 0, let samples = converted.int16ChannelData?[0] else { return }
    var sum: Float = 0
    for i in 0..<n {
        let s = Float(samples[i]) / 32768
        sum += s * s
    }
    level = (sum / Float(n)).squareRoot()
    frames += n
    out.write(Data(bytes: samples, count: n * 2))
}

let engine = AVAudioEngine()

func finish(_ line: String) {
    lock.lock()
    stopping = true
    lock.unlock()
    if recording && audioFile == nil {
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
    }
    lock.lock()
    out.closeFile()
    lock.unlock()
    status(line)
    exit(0)
}

func startMicrophone() {
    let input = engine.inputNode
    let format = input.outputFormat(forBus: 0)
    guard format.sampleRate > 0, format.channelCount > 0 else {
        finish("error no microphone found (System Settings > Sound > Input)")
        return
    }
    input.installTap(onBus: 0, bufferSize: 4096, format: format) { buffer, _ in write(buffer) }
    do {
        try engine.start()
    } catch {
        finish("error the microphone didn't start: \(error.localizedDescription)")
        return
    }
    recording = true
}

func startFile(_ url: URL) {
    let file: AVAudioFile
    do {
        file = try AVAudioFile(forReading: url)
    } catch {
        finish("error can't read \(url.path): \(error.localizedDescription)")
        return
    }
    recording = true
    DispatchQueue.global().async {
        let format = file.processingFormat
        let chunk = AVAudioFrameCount(format.sampleRate / 10)
        while let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk),
              (try? file.read(into: buffer)) != nil, buffer.frameLength > 0 {
            write(buffer)
            Thread.sleep(forTimeInterval: 0.1)
        }
        lock.lock()
        level = 0  // the file has ended: silence, as a microphone would give
        lock.unlock()
    }
}

if let url = audioFile {
    startFile(url)
} else {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized:
        startMicrophone()
    case .notDetermined:
        status("asking")
        AVCaptureDevice.requestAccess(for: .audio) { allowed in
            DispatchQueue.main.async { allowed ? startMicrophone() : finish("denied") }
        }
    default:
        finish("denied")
    }
}

Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { _ in
    lock.lock()
    let seconds = Double(frames) / target.sampleRate
    let now = level
    lock.unlock()
    if FileManager.default.fileExists(atPath: stopPath) || kill(parent, 0) != 0 || seconds >= maxSeconds {
        finish("done")
    } else if recording {
        status(String(format: "recording %.1f %.4f", seconds, now))
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)  // no Dock icon or menu bar
app.run()
