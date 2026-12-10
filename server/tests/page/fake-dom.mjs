// A stand-in document, just enough for the page's views to draw into it under Node: elements with attributes,
// children, text, classes and simple selectors (".a", "tag", "tag.a", "[attr]", and "A B" for a descendant). What it
// hands out has only what a browser's has: childNodes and querySelectorAll give a NodeList (length, index, item,
// forEach, entries, keys, values, iteration; no filter or map), children an HTMLCollection (length, index, item,
// namedItem, iteration; no forEach), classList a DOMTokenList's add, remove, toggle and contains. Its own lists are
// private arrays, so code that treats a NodeList as an array fails here as it fails in a browser.

function nodeList(items) {
  const list = Object.create(null);
  items.forEach((item, at) => { list[at] = item; });
  Object.defineProperties(list, {
    length: { value: items.length },
    item: { value: (at) => items[at] || null },
    forEach: { value: (callback, self) => items.forEach((item, at) => callback.call(self, item, at, list)) },
    entries: { value: () => items.entries() },
    keys: { value: () => items.keys() },
    values: { value: () => items.values() },
    [Symbol.iterator]: { value: () => items[Symbol.iterator]() },
  });
  return Object.freeze(list);
}

function htmlCollection(items) {
  const list = Object.create(null);
  items.forEach((item, at) => { list[at] = item; });
  Object.defineProperties(list, {
    length: { value: items.length },
    item: { value: (at) => items[at] || null },
    namedItem: { value: (name) => items.find((item) => item.getAttribute("id") === name || item.getAttribute("name") === name) || null },
    [Symbol.iterator]: { value: () => items[Symbol.iterator]() },
  });
  return Object.freeze(list);
}

class FakeNode {
  constructor() {
    this.parentNode = null;
    this._nodes = [];
  }
  get childNodes() {
    return nodeList(this._nodes);
  }
  get textContent() {
    return this._nodes.map((child) => child.textContent).join("");
  }
  set textContent(value) {
    this.replaceChildren(new FakeText(String(value)));
  }
}

class FakeText extends FakeNode {
  constructor(text) {
    super();
    this.text = text;
    this.nodeType = 3;
  }
  get textContent() {
    return this.text;
  }
  set textContent(value) {
    this.text = String(value);
  }
}

class FakeElement extends FakeNode {
  constructor(tag) {
    super();
    this.tagName = String(tag).toUpperCase();
    this.nodeType = 1;
    this._attrs = new Map();
    this.style = {};
    this.hidden = false;
    this.clientWidth = 1000;
    this.listeners = {};
    const element = this;
    this.classList = Object.freeze({
      add: (...names) => { const set = element._classes(); names.forEach((name) => set.add(name)); element._setClasses(set); },
      remove: (...names) => { const set = element._classes(); names.forEach((name) => set.delete(name)); element._setClasses(set); },
      toggle: (name, on) => { const set = element._classes(); const want = on === undefined ? !set.has(name) : Boolean(on); if (want) set.add(name); else set.delete(name); element._setClasses(set); return want; },
      contains: (name) => element._classes().has(name),
    });
  }
  _classes() {
    return new Set((this._attrs.get("class") || "").split(/\s+/).filter(Boolean));
  }
  _setClasses(set) {
    this._attrs.set("class", [...set].join(" "));
  }
  _elements() {
    return this._nodes.filter((child) => child instanceof FakeElement);
  }
  setAttribute(name, value) {
    this._attrs.set(name, String(value));
  }
  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  hasAttribute(name) {
    return this._attrs.has(name);
  }
  removeAttribute(name) {
    this._attrs.delete(name);
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = node instanceof FakeNode ? node : new FakeText(String(node));
      if (child.parentNode) child.parentNode._nodes = child.parentNode._nodes.filter((other) => other !== child);
      child.parentNode = this;
      this._nodes.push(child);
    }
  }
  appendChild(node) {
    this.append(node);
    return node;
  }
  replaceChildren(...nodes) {
    for (const child of this._nodes) child.parentNode = null;
    this._nodes = [];
    this.append(...nodes);
  }
  remove() {
    if (this.parentNode) this.parentNode._nodes = this.parentNode._nodes.filter((other) => other !== this);
    this.parentNode = null;
  }
  get children() {
    return htmlCollection(this._elements());
  }
  get childElementCount() {
    return this._elements().length;
  }
  get isConnected() {
    return true;
  }
  contains(node) {
    for (let at = node; at; at = at.parentNode) if (at === this) return true;
    return false;
  }
  addEventListener(type, handler) {
    (this.listeners[type] = this.listeners[type] || []).push(handler);
  }
  removeEventListener() {}
  focus() {
    globalThis.document.activeElement = this;
    this.focusCount = (this.focusCount || 0) + 1;
  }
  _matches(simple) {
    const tag = simple.match(/^[a-zA-Z0-9-]+/);
    if (tag && tag[0].toUpperCase() !== this.tagName) return false;
    for (const cls of simple.match(/\.[\w-]+/g) || []) if (!this._classes().has(cls.slice(1))) return false;
    for (const attr of simple.match(/\[[\w-]+\]/g) || []) if (!this._attrs.has(attr.slice(1, -1))) return false;
    return true;
  }
  _matchesAll(parts) {
    if (!this._matches(parts[parts.length - 1])) return false;
    let at = this.parentNode;
    for (let index = parts.length - 2; index >= 0; index -= 1) {
      while (at && !(at instanceof FakeElement && at._matches(parts[index]))) at = at.parentNode;
      if (!at) return false;
      at = at.parentNode;
    }
    return true;
  }
  _all(selector) {
    const parts = selector.trim().split(/\s+/);
    const found = [];
    const walk = (node) => {
      for (const child of node._elements()) {
        if (child._matchesAll(parts)) found.push(child);
        walk(child);
      }
    };
    walk(this);
    return found;
  }
  querySelectorAll(selector) {
    return nodeList(this._all(selector));
  }
  querySelector(selector) {
    return this._all(selector)[0] || null;
  }
}

// Puts the stand-in on the global object (document, Node, window and what the ribbon reads); returns the document.
export function installFakeDom() {
  const documentElement = new FakeElement("html");
  const doc = {
    documentElement,
    activeElement: null,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (namespace, tag) => new FakeElement(tag),
    createTextNode: (text) => new FakeText(text),
    getElementById: () => null,
    visibilityState: "visible",
    addEventListener() {},
    querySelectorAll: () => nodeList([]),
  };
  globalThis.document = doc;
  globalThis.Node = FakeNode;
  globalThis.window = globalThis.window || { addEventListener() {}, removeEventListener() {}, devicePixelRatio: 1 };
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => "64px" });
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  return doc;
}

export function element(tag) {
  return new FakeElement(tag);
}

// A stand-in clock: Date.now gives `now` while `body` runs, and the real clock again after, also when it throws. The
// page reads the time only through Date.now (and Node's timers do not read it), so an age a test checks ("read 30 s
// ago") is the same however long the machine takes between the test's reading of the clock and the view's.
export async function atFixedClock(now, body) {
  const real = Date.now;
  Date.now = () => now;
  try {
    return await body();
  } finally {
    Date.now = real;
  }
}
