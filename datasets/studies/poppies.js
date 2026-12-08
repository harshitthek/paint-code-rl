const flowers = COUNT;
for (let i = 0; i < flowers; i++) {
    const x = 110 + i * 380 / (flowers - 1);
    const y = 185 + 54 * sin(i * 2.3 + 0.8);
    stroke(INK); strokeWeight(3); noFill();
    bezier(x-24,540, x+30,418, x-22,y+80, x,y);
    for (let j = 0; j < 3; j++) {
        const ly = 345 + j*40, lx = x - 8, side = j%2 ? -1 : 1;
        fill(LEAF); noStroke();
        beginShape(); vertex(lx,ly+20);
        bezierVertex(lx+side*34,ly+12,lx+side*41,ly-10,lx+side*46,ly-27);
        bezierVertex(lx+side*17,ly-20,lx+side*8,ly,lx,ly+20); endShape(CLOSE);
    }
    for (let k=0;k<5;k++) {
        const a = k*TWO_PI/5 + i;
        push(); translate(x,y); rotate(a);
        fill(k%2 ? PIGMENT : LIGHT); noStroke();
        beginShape(); vertex(0,7); bezierVertex(-49,-9,-61,-58,-30,-66);
        bezierVertex(-6,-85,31,-64,37,-45); bezierVertex(44,-22,25,2,0,7); endShape(CLOSE);
        stroke(INK); strokeWeight(0.8);
        for(let v=-2;v<=2;v++) line(v*2,-3,v*11,-40-3*cos(v));
        pop();
    }
    fill(INK); noStroke(); ellipse(x,y,24,19);
    brush.set("cpencil", INK, 0.7);
    for(let s=0;s<17;s++) {
        const a=s*TWO_PI/17; brush.line(x+10*cos(a),y+8*sin(a),x+18*cos(a),y+15*sin(a));
    }
}
