// Saves a 1280x640 social preview image (GitHub repo card) of the hero. API on :8000 and dashboard on :3000 must be running.
import puppeteer from "puppeteer-core";
const out = process.argv[2] || "../docs/media/social-preview.png";
const chrome = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const b = await puppeteer.launch({ executablePath: chrome, headless: "new" });
const p = await b.newPage(); await p.setViewport({ width: 1280, height: 640 });
await p.goto("http://localhost:3000", { waitUntil: "networkidle0" }); await p.waitForSelector("#rain");
await new Promise((r) => setTimeout(r, 3500));
await p.screenshot({ path: out }); await b.close(); console.log(out);
