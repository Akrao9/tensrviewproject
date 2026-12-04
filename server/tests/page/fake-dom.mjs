// A stand-in document, just enough for the page's views to draw into it under Node: elements with attributes,
// children, text, classes and simple selectors (".a", "tag", "tag.a", "[attr]", and "A B" for a descendant).

class FakeNode {
  constructor() {
    this.parentNode = null;
    this.childNodes = [];
  }
  get textContent() {
    return this.childNodes.map((child) => child.textContent).join("");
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
    this.attributes = new Map();
    this.style = {};
    this.hidden = false;
    this.clientWidth = 1000;
    this.listeners = {};
    const element = this;
    this.classList = {
      add: (...names) => names.forEach((name) => element._classes().add(name) && element._saveClasses()),
      remove: (...names) => { const set = element._classes(); names.forEach((name) => set.delete(name)); element._setClasses(set); },
      toggle: (name, on) => { const set = element._classes(); const want = on === undefined ? !set.has(name) : Boolean(on); if (want) set.add(name); else set.delete(name); element._setClasses(set); return want; },
      contains: (name) => element._classes().has(name),
    };
  }
  _classes() {
    return new Set((this.attributes.get("class") || "").split(/\s+/).filter(Boolean));
  }
  _setClasses(set) {
    this.attributes.set("class", [...set].join(" "));
  }
  _saveClasses() {
    return true;
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }
  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }
  hasAttribute(name) {
    return this.attributes.has(name);
  }
  removeAttribute(name) {
    this.attributes.delete(name);
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = node instanceof FakeNode ? node : new FakeText(String(node));
      if (child.parentNode) child.parentNode.childNodes = child.parentNode.childNodes.filter((other) => other !== child);
      child.parentNode = this;
      this.childNodes.push(child);
    }
  }
  appendChild(node) {
    this.append(node);
    return node;
  }
  replaceChildren(...nodes) {
    for (const child of this.childNodes) child.parentNode = null;
    this.childNodes = [];
    this.append(...nodes);
  }
  remove() {
    if (this.parentNode) this.parentNode.childNodes = this.parentNode.childNodes.filter((other) => other !== this);
    this.parentNode = null;
  }
  get children() {
    return this.childNodes.filter((child) => child instanceof FakeElement);
  }
  get childElementCount() {
    return this.children.length;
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
    for (const attr of simple.match(/\[[\w-]+\]/g) || []) if (!this.attributes.has(attr.slice(1, -1))) return false;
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
  querySelectorAll(selector) {
    const parts = selector.trim().split(/\s+/);
    const found = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (child._matchesAll(parts)) found.push(child);
        walk(child);
      }
    };
    walk(this);
    return found;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

// Puts the stand-in on the global object (document, Node, window and what the ribbon reads); returns the document.
export function installFakeDom() {
  const documentElement = new FakeElement("html");
  const doc = {
    documentElement,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (namespace, tag) => new FakeElement(tag),
    createTextNode: (text) => new FakeText(text),
    getElementById: () => null,
    visibilityState: "visible",
    addEventListener() {},
    querySelectorAll: () => [],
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
