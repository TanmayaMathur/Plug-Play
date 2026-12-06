const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const path = require("node:path");
const assert = require("node:assert/strict");
(async () => {
 const url = process.env.STUDIO_URL || "http://127.0.0.1:18766";
 const browser = await chromium.launch({executablePath:process.env.CHROME_BIN, headless:true, args:["--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream","--use-file-for-fake-audio-capture="+path.resolve(".local/demo.wav")]});
 try{
  const context=await browser.newContext({ viewport:{width:1360,height:1050},permissions:["microphone"] });
  await context.route("**/*",r=>r.request().url().startsWith(url + "/")?r.continue():r.abort());
  const page=await context.newPage();
  const errors=[];
  page.on("pageerror",e=>errors.push(e.name));
  await page.goto(url);
  await page.locator("#status").getByText("Ready.",{exact:true}).waitFor();
  await page.locator("#document").setInputFiles({name:"context.txt",mimeType:"text/plain",buffer:Buffer.from("Studio example project notes.")});
  await page.locator("#upload").click();
  await page.getByText("Studio example project notes.",{exact:true}).waitFor();
  await page.locator("#text").fill("Give me a short status update.");
  await page.locator("#speak").check();
  await page.locator("#send").click();
  await page.getByText("[Mock response] Give me a short status update.",{exact:false}).waitFor();
  const output = page.locator("#output-audio audio");
  await output.waitFor();
  await output.evaluate(audio => audio.play());
  assert.equal(await output.evaluate(audio => audio.duration > 0), true);
  await page.locator("#file").setInputFiles(".local/demo.wav");
  await page.locator("#process").click();
  await page.getByText("[Mock response] Demo audio received.",{exact:false}).waitFor();
  await page.screenshot({path:"docs/studio-screenshot.png",fullPage:true});
  await page.locator("#record").click();
  await page.getByText("Recording…",{exact:true}).waitFor();
  await page.waitForTimeout(1100);
  await page.locator("#stop").click();
  await page.getByText("Recording ready.",{exact:true}).waitFor();
  await page.locator("#process").click();
  await page.getByText("[Mock response] Demo audio received.",{exact:false}).nth(1).waitFor();
  await page.route("**/v1/chat", async route => {
    await route.fulfill({status:503, json:{error:{message:"Synthetic recovery test"}}});
  }, {times:1});
  await page.locator("#text").fill("Recovery check");
  await page.locator("#send").click();
  await page.getByText("Synthetic recovery test", {exact:true}).waitFor();
  await page.locator("#retry").click();
  await page.getByText("[Mock response] Recovery check", {exact:false}).waitFor();
  await page.locator("#clear").click();
  await page.getByText("No document attached.",{exact:true}).waitFor();
  await page.locator("#reset").click();
  await page.locator("#status").getByText("Ready.",{exact:true}).waitFor();
  assert.equal(await page.locator("#history article").count(),0);
  await page.setViewportSize({width:390,height:844});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth === innerWidth),true);
  await page.screenshot({path:".local/studio-mobile.png",fullPage:true});
  assert.equal(errors.length,0);
  console.log(JSON.stringify({status:"PASS",checks:["startup","context upload and clear","text route",
  "audio upload","rendered audio player","recording with controlled microphone fixture","session reset","error and retry",
  "390 px viewport","no browser JavaScript errors"]}));
 } finally {await browser.close()}
})().catch(error=>{console.error(error.message);process.exitCode=1});
