// Keep resource limits and request interception in the same renderer as demo mode.
// Only the sketch lifecycle and error reporting differ.
function strictSketch(code, seed) {
    const program = '"use strict";\n' + code +
        '\n;return {setup: typeof setup === "function" && setup,' +
        ' draw: typeof draw === "function" && draw,' +
        ' preload: typeof preload === "function" && preload};';
    const literal = JSON.stringify(program).replace(/</g, '\\u003c');
    return `(() => {
        window.renderComplete = false;
        const originalCanvas = p5.prototype.createCanvas;
        p5.prototype.createCanvas = function (width, height, ...args) {
            if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 800)) {
                throw new RangeError("Canvas dimensions must be in 1..800");
            }
            return originalCanvas.call(this, width, height, ...args);
        };
        window.addEventListener("error", () => { window.renderComplete = true; });
        window.addEventListener("unhandledrejection", event => {
            setTimeout(() => { throw new Error(String(event.reason)); }, 0);
        });
        for (const name of ["loadImage", "loadFont", "loadShader", "loadJSON", "loadStrings", "loadTexture"]) {
            p5.prototype[name] = function () { throw new Error("External asset loaders are unavailable: " + name); };
        }
        const sketch = new Function(${literal})();
        if (!sketch.setup) throw new Error("A self-contained setup() is required");
        if (sketch.preload) throw new Error("preload() is unavailable in strict mode");
        window.setup = function () {
            pixelDensity(1);
            randomSeed(${Number(seed) >>> 0});
            noiseSeed(${Number(seed) >>> 0});
            sketch.setup();
        };
        window.draw = function () {
            if (sketch.draw) sketch.draw();
            noLoop();
            requestAnimationFrame(() => requestAnimationFrame(() => { window.renderComplete = true; }));
        };
    })();`;
}
module.exports = { strictSketch };
