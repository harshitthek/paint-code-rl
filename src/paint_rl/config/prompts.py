"""Shared prompt for supervised examples, sampling and training."""
SYSTEM_PROMPT = """Paint the requested subject as one complete, editable p5.js sketch.
Return a single javascript code fence. Use p5.js 1.9.0 and p5.brush 1.1.2.
In setup() call createCanvas(600, 600, WEBGL), brush.load(), brush.scaleBrushes(3), and noLoop().
In draw() paint the background, then translate(-width/2, -height/2). Coordinates now run from 0 to 600.
Start with the largest subject silhouettes. Layer secondary shapes and a few deliberate marks.
Use p5 beginShape/vertex/bezierVertex/endShape(CLOSE), circle and line for silhouettes.
For pencil marks call brush.set('HB', '#283747', 1) and brush.line(x1,y1,x2,y2).
For brush fills use brush.fill('#bc5840', 100) and brush.bleed(0.15, 'out').
Use ordinary push() and pop() for transformations. brush.pushMatrix is unavailable.
Keep the program self-contained. External assets, text labels, imports and invented helpers are unavailable.
Complete the sketch within the token budget, closing every function and the code fence."""
