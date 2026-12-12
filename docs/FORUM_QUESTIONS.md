# Questions to post in the challenge forum (not posted; I have no forum access)

1. TTFAB: is "from the moment the user finishes an utterance" measured from the last
   speech sample (what I measure) or from the VAD end-of-speech decision?
2. Is a fully local stack (small VLM on-device) acceptable, or must a hosted model be used?
3. Barge-in "within 150 ms": from speech onset, or from when the system detects speech?
   I report both (onset-to-stop and detection-to-stop).
4. Is a simulated demo (scripted mic and camera input driving the real server) acceptable
   alongside, or instead of, a live webcam recording?
5. Is there a reference dataset for "visual-verbal accuracy"? I used synthetic scenes plus
   five COCO photos with keyword-matched answers.
