noStroke(); fill(LIGHT); circle(446,148,91);
fill(LEAF); beginShape(); vertex(0,439);
for(let x=0;x<=600;x+=20) vertex(x,423+9*sin(x/60)); vertex(600,600); vertex(0,600); endShape(CLOSE);
for(let i=0;i<COUNT;i++){
    const x=89+i*396/(COUNT-1), y=361+22*sin(i*2), s=i%2 ? 0.8 : 1;
    push(); translate(x,y); scale(s);
    stroke(INK); strokeWeight(2.5); line(-8,5,-15,95); line(2,5,13,88); line(13,88,28,90);
    noStroke(); fill(PIGMENT);
    beginShape(); vertex(-52,-8); bezierVertex(-31,-23,-8,-41,14,-28);
    bezierVertex(31,-20,26,0,6,7); bezierVertex(-9,13,-34,4,-52,-8); endShape(CLOSE);
    noFill(); stroke(PIGMENT); strokeWeight(10);
    bezier(10,-18,57,-52,-5,-64,31,-95);
    noStroke(); fill(PIGMENT); ellipse(33,-95,24,14); fill(INK); triangle(43,-98,74,-93,43,-91); circle(38,-96,3);
    brush.set("cpencil", INK, 0.7);
    for(let f=0;f<5;f++) brush.line(-37+f*3,-7+f*2,8+f,-25+f*2);
    pop();
}
stroke(PAPER); strokeWeight(1.3);
for(let r=0;r<24;r++){ const x=random(32,545),y=random(463,560); line(x,y,x+random(8,37),y); }
