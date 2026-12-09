// Records the landing page (rain slider driving the flood scene, then the drain map) frame by frame and builds a GIF.
// Needs the API on :8000, the dashboard on :3000 (npm run dev), Chrome and ffmpeg.
// Usage: node scripts/record-demo.mjs [http://localhost:3000] [../docs/media/demo]
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
const [base = "http://localhost:3000", out = "../docs/media/demo"] = process.argv.slice(2);
const W = 1280, H = 900, FPS = 12;
const frames = path.resolve(out + "_frames"); fs.rmSync(frames, { recursive: true, force: true }); fs.mkdirSync(frames, { recursive: true });
const chrome = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const browser = await puppeteer.launch({ executablePath: chrome, headless: "new", args: [`--window-size=${W},${H}`] });
const page = await browser.newPage(); await page.setViewport({ width: W, height: H, deviceScaleFactor: 1 });
let n = 0;
const shot = async () => page.screenshot({ path: path.join(frames, `f${String(n++).padStart(4, "0")}.jpg`), type: "jpeg", quality: 88 });
const hold = async (sec) => { for (let i = 0; i < sec * FPS; i++) { await shot(); await new Promise((r) => setTimeout(r, 1000 / FPS - 40)); } };
const setRain = (v) => page.evaluate((v) => {
  const el = document.getElementById("rain");
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(el, String(v));
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new PointerEvent("pointerup", { bubbles: true }));
}, v);

await page.goto(base, { waitUntil: "networkidle0" });
await page.waitForSelector("#rain");
await new Promise((r) => setTimeout(r, 2500));
for (const [rain, sec] of [[45, 2], [0, 3], [30, 3], [60, 3.5], [100, 3.5], [20, 3]]) { await setRain(rain); await hold(sec); }
// scroll down to the drain map
const y1 = await page.evaluate(() => document.getElementById("product").getBoundingClientRect().top + scrollY - 70);
for (let i = 0; i <= 18; i++) { await page.evaluate((y) => window.scrollTo(0, y), (y1 * i) / 18); await shot(); }
await hold(2);
await browser.close();

const gif = out + ".gif";
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-framerate", String(FPS), "-i", path.join(frames, "f%04d.jpg"),
  "-vf", `scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4`, gif]);
fs.rmSync(frames, { recursive: true, force: true });
console.log(gif, (fs.statSync(gif).size / 1e6).toFixed(1) + " MB");
