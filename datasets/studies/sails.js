noStroke(); fill(LIGHT); circle(435,145,85);
fill(LEAF); beginShape(); vertex(0,287);
for(let x=0;x<=600;x+=12) vertex(x,260-19*sin(x/62)-11*sin(x/25));
vertex(600,310); vertex(0,310); endShape(CLOSE);
fill(LEAF); rect(0,297,600,303);
for(let i=0;i<COUNT;i++) {
    const x=95+i*396/(COUNT-1), y=363+35*sin(i*2);
    fill(INK); noStroke(); quad(x-49,y,x+51,y,x+33,y+16,x-31,y+16);
    stroke(INK); strokeWeight(2); line(x,y-104,x,y);
    fill(PAPER); triangle(x-4,y-99,x-4,y-3,x-42,y-3);
    fill(PIGMENT); triangle(x+3,y-86,x+3,y-4,x+45,y-4);
    brush.set("HB", INK, 0.8);
    brush.line(x-42,y-2,x-3,y-98); brush.line(x+3,y-85,x+44,y-3);
    stroke(PAPER); strokeWeight(1.4);
    for(let r=0;r<11;r++) {
        const cx=x+7*sin(r*1.2), w=(12-r)*2.9;
        line(cx-w,y+25+6*r,cx+w,y+25+6*r);
    }
}
noFill(); stroke(INK); strokeWeight(2);
for(let i=0;i<4;i++) { const x=75+i*31,y=128+13*sin(i); arc(x,y,16,9,PI,TWO_PI); arc(x+16,y,16,9,PI,TWO_PI); }
