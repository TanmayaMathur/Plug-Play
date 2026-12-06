const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const path = require("node:path");
const fs = require("node:fs");
const assert = require("node:assert/strict");
(async () => {
 const url = process.env.STUDIO_URL || "http://127.0.0.1:18766";
 const browser = await chromium.launch({executablePath:process.env.CHROME_BIN, headless:true, args:["--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream","--use-file-for-fake-audio-capture="+path.resolve(".local/demo.wav")]});
 try{
  const context=await browser.newContext({ viewport:{width:1360,height:1050},permissions:["microphone"] });
  await context.route("**/*",r=>r.request().url().startsWith(url + "/")?r.continue():r.abort());
  const page=await context.newPage();
  const errors=[];
  let offlineChecked = false, whisperSpeechChecked = false;
  page.on("pageerror",e=>errors.push(e.name));
  await page.goto(url);
  await page.locator("#status").getByText("Ready.",{exact:true}).waitFor();
  await page.locator("#stt").selectOption("mock");
  await page.locator("#tts").selectOption("tone");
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
  if (await page.locator("#tts option[value=offline]").count()) {
    await page.locator("#tts").selectOption("offline");
    await page.locator("#text").fill("Local speech verification.");
    await page.locator("#send").click();
    await page.getByText("[Mock response] Local speech verification.", {exact:false}).waitFor();
    const speech = page.locator("#output-audio audio");
    await speech.evaluate(audio => audio.play());
    assert.equal(await speech.evaluate(audio => audio.duration > 1), true);
    offlineChecked = true;
    if (fs.existsSync(".local/jfk.wav") && await page.locator("#stt option[value=whisper]").count()) {
      await page.locator("#stt").selectOption("whisper");
      await page.locator("#language").selectOption("en");
      await page.locator("#file").setInputFiles(".local/jfk.wav");
      await page.locator("#process").click();
      await page.locator("#history article").filter({hasText:"my fellow Americans"}).first().waitFor({timeout:45000});
      const spoken = page.locator("#output-audio audio");
      await spoken.evaluate(audio => audio.play());
      assert.equal(await spoken.evaluate(audio => audio.duration > 1), true);
      whisperSpeechChecked = true;
    }
    await page.screenshot({path:"docs/studio-screenshot.png",fullPage:true});
  } else {
    await page.screenshot({path:"docs/studio-screenshot.png",fullPage:true});
  }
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
  "audio upload","rendered audio player", ...(offlineChecked ? ["offline voice playback"] : []), ...(whisperSpeechChecked ? ["Whisper upload to mock LLM to offline speech playback"] : []),"recording with controlled microphone fixture","session reset","error and retry",
  "390 px viewport","no browser JavaScript errors"]}));
 } finally {await browser.close()}
})().catch(error=>{console.error(error.message);process.exitCode=1});
