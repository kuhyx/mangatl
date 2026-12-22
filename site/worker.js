// Runs the repo's Python in Pyodide, off the page's thread.
importScripts("/apps/shared/pyodide/pyodide.js");

const ready = (async () => {
  const py = await loadPyodide({ indexURL: "/apps/shared/pyodide/" });
  await py.loadPackage("pillow");
  const grab = async (url) => {
    const reply = await fetch(url);
    if (!reply.ok) throw new Error(`${url}: ${reply.status}`);
    return reply.arrayBuffer();
  };
  py.unpackArchive(await grab("mangatl.zip"), "zip", { extractDir: "/home/pyodide" });
  py.FS.writeFile("/home/pyodide/font.ttf", new Uint8Array(await grab("ComicNeue-Bold.ttf")));
  return { py, bridge: py.pyimport("mangatl.browser.bridge") };
})();

onmessage = async ({ data: { id, call, args } }) => {
  try {
    const { py, bridge } = await ready;
    const given = args.map((a) => (a instanceof Uint8Array ? py.toPy(a).tobytes() : a));
    if (call === "render") given.push("/home/pyodide/font.ttf");
    let result = bridge[call](...given);
    if (result?.toJs) {
      const proxy = result;
      result = proxy.toJs();
      proxy.destroy();
    }
    postMessage({ id, result });
  } catch (error) {
    const lines = String(error.message || error).trim().split("\n");
    postMessage({ id, error: lines[lines.length - 1].replace(/^\w*Error: /, "") });
  }
};
