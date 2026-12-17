# Demo aur viva

1. Historical scan mein d.png kholo. Pehle daraarein dikhao. Pipeline stages mein Bright, Dark, Classical, Probability, Mask aur Repaired dikhao. Output aik hi hai.
2. Controlled test mein 512 px rakho. Measurements mein MSE kam aur PSNR aur SSIM zyada behtar hain. Ground truth sirf evaluation ko milta hai. Real upload ki original photo nahi hoti, is liye accuracy claim nahi karte.
3. Detection & tone mein threshold 42 se 70 karo. Apply settings dabao. Classical map mein kam candidates aa sakte hain. Neural evidence ki wajah se final mask phir bhi similar reh sakta hai. Otsu apna threshold nikalta hai.
4. Brush mein Repair se missed scratch par drag karo. Protect kisi asli edge ko bachata hai. Apply repair ke baad Export ready dekho.
5. Code change ke liye pipeline.py mein detect ka 0.65 local standard deviation ka weight hai. Zyada weight se texture mein threshold barhta hai. engine.py mein tiny ki 20 pixel limit aur inference.py mein probability ka 256 input dekho. Code change ke baad browser reload karke fresh session mein demo karo.

Top-hat bright thin marks, black-hat dark thin marks. Opening erosion phir dilation hai. Closing iska ulta hai. Telea chotay gaps ko neighbours se fill karta hai. LaMa larger mask mein plausible texture estimate karta hai. Microsoft U-Net normal aur inverted gray se scratch score deta hai. Dono pretrained hain. Is project mein training nahi ki gayi.

Mask ki white jagah par local repair hoti hai. Black ko local repair skip karti hai. Tone aur denoising poori image par hain. Bari missing aankh ka original shape verify nahi kar sakte. PSNR mein 10 log10(255 squared / MSE) use hota hai. F1 precision aur recall ka harmonic mean hai.
