"""Two worked examples and a fixed opening for a separate inference comparison."""

OPENING = """function setup() {
  createCanvas(600, 600, WEBGL);
  brush.load();
  brush.scaleBrushes(3);
  noLoop();
}
function draw() {
  background('#f8edda');
  translate(-width/2, -height/2);
  noStroke();
"""

EXAMPLES = (
    (
        "A still life of two golden pears in a striped blue bowl.",
        """
  // Table and cast shadow
  fill('#cb9271'); rect(0,390,600,210);
  fill('#805454'); ellipse(326,493,392,40);
  // Large fruits, stems and leaves
  for (let i=0; i<2; i++) {
    const x=212+i*161, y=281+i*24;
    fill(i===0 ? '#e4a43c' : '#d68332');
    ellipse(x,y,180,204); ellipse(x,y-73,112,160);
    fill('#ffce62'); ellipse(x-27,y-23,85,142);
    stroke('#4b3831'); strokeWeight(9); line(x,y-140,x+13,y-192); noStroke();
    fill('#426b5a'); ellipse(x+47,y-176,86,31);
  }
  // The rim overlaps the fruit
  fill('#21415b'); arc(300,333,472,330,0,PI,CLOSE);
  stroke('#a6c7bf'); strokeWeight(8);
  line(103,383,497,383); line(139,423,461,423);
  brush.set('HB','#453732',1);
  for(let i=0;i<16;i++) brush.line(244+i*5,467,253+i*5,486);
}""",
    ),
    (
        "A red lighthouse on dark cliffs above the sea.",
        """
  // Place the horizon well below the focal point
  fill('#93bec3'); rect(0,0,600,386);
  fill('#285573'); rect(0,386,600,214);
  fill('#263342'); quad(0,374,325,317,486,600,0,600);
  // Tapered tower, broad stripe, lantern and roof
  fill('#fff1d4'); quad(159,351,188,136,268,136,295,351);
  fill('#be493b'); quad(170,266,177,210,278,210,285,266);
  fill('#242d40'); rect(176,117,104,20); rect(210,294,36,57);
  fill('#ffda77'); rect(195,67,66,50);
  fill('#be493b'); triangle(173,67,228,26,283,67);
  // Broken glints and pencil shading
  stroke('#d6e6d7'); strokeWeight(3);
  for(let i=0;i<22;i++) {
    const x=461+42*sin(i*2), y=403+i*8;
    line(x,y,x+26+13*cos(i),y);
  }
  brush.set('HB','#38334a',1);
  for(let i=0;i<22;i++) brush.line(252+i,150+i*8,265+i,157+i*8);
}""",
    ),
)


def guided_input(tokenizer, prompt):
    messages = [
        {
            "role": "system",
            "content": (
                "Draw the requested subject as a bold illustrated print. Return one complete fenced "
                "javascript sketch like the examples. The canvas is already set up. Continue draw() "
                "with simple p5 geometry. The top left is (0,0), bottom right (600,600). Make the main "
                "silhouettes fill most of the page. Use a limited palette of quoted hex colors. Layer "
                "distinctive details over large shapes. Use only ordinary p5 shapes, loops, fill, "
                "stroke and transforms. For pencil accents the global brush already exists. Only use "
                "brush.set and brush.line as shown. No imports, preload, labels or external assets. "
                "Finish draw() and close the fence."
            ),
        }
    ]
    for request, body in EXAMPLES:
        messages.extend(
            [
                {"role": "user", "content": request},
                {"role": "assistant", "content": "```javascript\n" + OPENING + body + "\n```"},
            ]
        )
    messages.append({"role": "user", "content": prompt})
    prefix = "```javascript\n" + OPENING
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    ) + prefix, prefix
