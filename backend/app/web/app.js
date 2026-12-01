"use strict";

const $ = (id) => document.getElementById(id);
const conversationId = crypto.randomUUID();
const cart = new Map();
const catalog = new Map();
const receipts = new Map();
const currency = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 2 });
const dialog = $("dialog");
const body = $("dialog-body");
let browseVersion = 0;
let noticeTimer;
let recognition;
let checkoutBusy = false;
let pendingOutcome = false;

const copy = {
  en: {
    found: (count) => `Found ${count} matching ${count === 1 ? "product" : "products"} in the demo catalog.`,
    none: "No matching products. Try a brand, model, or budget.",
    compare: "You can compare prices and stock in the catalog below.",
    cart: "Your cart is open. You can review quantities and prepare a demo order or reservation.",
  },
  te: {
    found: (count) => `నమూనా కేటలాగ్‌లో ${count} ఉత్పత్తులు దొరికాయి.`,
    none: "సరిపోయే ఉత్పత్తులు దొరకలేదు. బ్రాండ్ లేదా బడ్జెట్‌ను ప్రయత్నించండి.",
    compare: "దిగువ కేటలాగ్‌లో ధరలు, స్టాక్‌ను పోల్చవచ్చు.",
    cart: "మీ కార్ట్ తెరిచాను. పరిమాణాలను చూసి నమూనా ఆర్డర్ లేదా రిజర్వేషన్ సిద్ధం చేయవచ్చు.",
  },
  "te-en": {
    found: (count) => `Demo catalog లో ${count} matching products దొరికాయి.`,
    none: "Matching products దొరకలేదు. Brand లేదా budget తో మళ్ళీ ప్రయత్నించండి.",
    compare: "కింద catalog లో prices, stock compare చేయవచ్చు.",
    cart: "మీ cart తెరిచాను. Quantities చూసి demo order లేదా reservation సిద్ధం చేయండి.",
  },
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(label, style, action) {
  const node = element("button", `button ${style}`, label);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

async function api(path, payload) {
  const headers = { "X-Charan-Web": "1" };
  const options = { headers, credentials: "same-origin" };
  if (payload !== undefined) {
    headers["Content-Type"] = "application/json";
    options.method = "POST";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error?.message || "The request could not be completed.");
    error.code = result.error?.code;
    error.status = response.status;
    throw error;
  }
  return result;
}

function price(amount) {
  return currency.format(Number(amount));
}

function note(message) {
  const banner = $("announcement");
  banner.textContent = message;
  banner.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { banner.hidden = true; }, 3300);
}

function showDialog(title, ...children) {
  $("dialog-title").textContent = title;
  body.replaceChildren(...children);
  if (!dialog.open) dialog.showModal();
}

function navigate() {
  const labels = { assistant: "Assistant", catalog: "Catalog", orders: "Orders & reservations", support: "Support" };
  const target = location.hash.slice(1);
  const active = Object.hasOwn(labels, target) ? target : "assistant";
  for (const view of document.querySelectorAll(".view")) {
    view.hidden = view.id !== active && !(active === "assistant" && view.id === "catalog");
  }
  for (const link of document.querySelectorAll(".navigation a")) {
    if (link.hash === `#${active}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("page-name").textContent = labels[active];
  if (active === "orders") renderOrders();
  if (active === "support") loadStore();
}

async function loadStore() {
  try {
    const { data } = await api("/api/v1/store");
    $("store-info").textContent = `${data.name} · ${data.hours}`;
  } catch (error) {
    $("store-info").textContent = error.message;
  }
}

async function checkConnection() {
  const connection = $("connection");
  try {
    const health = await api("/health");
    if (health.status !== "ok") throw new Error("Backend unavailable");
    connection.classList.remove("offline");
    connection.lastElementChild.textContent = "Backend online";
  } catch {
    connection.classList.add("offline");
    connection.lastElementChild.textContent = "Backend offline";
  }
}

function stockLabel(id) {
  return api(`/api/v1/inventory/${encodeURIComponent(id)}`).then(({ data }) => data);
}

function updateBrands(products) {
  const brands = new Set(Array.from($("brand-filter").options, (option) => option.value));
  for (const product of products) {
    catalog.set(product.sku, product);
    if (!brands.has(product.brand)) {
      $("brand-filter").add(new Option(product.brand, product.brand));
      brands.add(product.brand);
    }
  }
}

function productCard(product, index) {
  const card = element("article", index % 2 ? "product alt" : "product");
  const art = element("div", "product-art");
  art.setAttribute("aria-hidden", "true");
  art.append(element("span", "device"));
  const details = element("div", "product-copy");
  const stock = element("p", "product-meta", "Checking stock…");
  const actions = element("div", "product-actions");
  const add = button("Add to cart", "primary", () => addToCart(product));
  add.disabled = true;
  actions.append(button("Details", "outline", () => showDetails(product)), add);
  stockLabel(product.sku).then((data) => {
    stock.textContent = data.available ? `${data.quantity} available` : "Out of stock";
    add.disabled = !data.available;
  }).catch(() => { stock.textContent = "Stock unavailable"; });
  const footer = element("div", "product-footer");
  footer.append(element("strong", "", price(product.unit_price)), actions);
  details.append(element("p", "product-meta", product.brand), element("h3", "", product.name), stock, footer);
  card.append(art, details);
  return card;
}

async function browse() {
  const version = ++browseVersion;
  const params = new URLSearchParams();
  if ($("search-input").value.trim()) params.set("q", $("search-input").value.trim());
  if ($("brand-filter").value) params.set("brand", $("brand-filter").value);
  if ($("price-filter").value) params.set("max_price", $("price-filter").value);
  const grid = $("product-grid");
  const status = $("catalog-status");
  grid.setAttribute("aria-busy", "true");
  status.textContent = "Loading products…";
  try {
    const { data } = await api(`/api/v1/products/search?${params}`);
    if (version !== browseVersion) return null;
    updateBrands(data.products);
    grid.replaceChildren(...data.products.map(productCard));
    status.textContent = `${data.products.length} ${data.products.length === 1 ? "product" : "products"} · Demo data`;
    return data.products.length;
  } catch (error) {
    if (version !== browseVersion) return null;
    grid.replaceChildren();
    status.textContent = error.code === "MISSING_PRODUCT" ? "No products match these filters." : error.message;
    return error.code === "MISSING_PRODUCT" ? 0 : null;
  } finally {
    if (version === browseVersion) grid.setAttribute("aria-busy", "false");
  }
}

async function showDetails(product) {
  const loading = element("p", "hint", "Loading product details…");
  showDialog(product.name, loading);
  try {
    const { data } = await api(`/api/v1/products/${encodeURIComponent(product.sku)}`);
    const stock = await stockLabel(product.sku).catch(() => null);
    if (!dialog.open || !loading.isConnected) return;
    const details = data.products[0];
    const actions = element("div", "dialog-actions");
    const add = button("Add to cart", "primary", () => addToCart(details));
    add.disabled = !stock?.available;
    actions.append(add);
    showDialog(details.name,
      element("p", "product-meta", `${details.brand} · ${details.sku}`),
      element("p", "", details.description),
      element("p", "total", price(details.unit_price)),
      element("p", "hint", stock ? `${stock.quantity} available in demo inventory` : "Stock unavailable"),
      actions);
  } catch (error) {
    if (loading.isConnected) loading.textContent = error.message;
  }
}

function setCartCount() {
  $("cart-count").textContent = Array.from(cart.values()).reduce((sum, line) => sum + line.quantity, 0);
}

function addToCart(product) {
  const quantity = (cart.get(product.sku)?.quantity || 0) + 1;
  if (quantity > 99) return note("The cart limit is 99 per product.");
  cart.set(product.sku, { product, quantity });
  setCartCount();
  note(`${product.name} added to your cart.`);
}

function renderCart() {
  const rows = Array.from(cart.values()).map(({ product, quantity }) => {
    const row = element("div", "cart-line");
    const controls = element("div", "cart-controls");
    for (const [label, delta] of [["−", -1], ["+", 1]]) {
      const control = button(label, "outline", () => {
        const next = quantity + delta;
        if (!next) cart.delete(product.sku);
        else cart.set(product.sku, { product, quantity: next });
        setCartCount();
        renderCart();
      });
      control.disabled = checkoutBusy || quantity + delta > 99;
      control.setAttribute("aria-label", `${delta > 0 ? "Add" : "Remove"} one ${product.name}`);
      if (delta > 0) controls.append(element("span", "", quantity));
      controls.append(control);
    }
    row.append(element("strong", "", product.name), controls);
    return row;
  });
  if (!rows.length) return showDialog("Your cart", element("p", "hint", "Your cart is empty. Add a product from the catalog."));
  const actions = element("div", "dialog-actions");
  for (const [label, type, style] of [["Review order", "orders", "primary"], ["Review reservation", "reservations", "outline"]]) {
    const action = button(label, style, () => prepare(type));
    action.disabled = checkoutBusy || pendingOutcome;
    actions.append(action);
  }
  const subtotal = Array.from(cart.values()).reduce((sum, line) => sum + Number(line.product.unit_price) * line.quantity, 0);
  showDialog("Your cart", ...rows, element("p", "total", `Estimated subtotal ${price(subtotal)}`),
    element("p", "hint", pendingOutcome ? "A previous confirmation needs status review. New checkout is paused in this tab." : "The backend checks prices and stock before confirmation."), actions);
}

async function prepare(type) {
  if (checkoutBusy || pendingOutcome) return;
  checkoutBusy = true;
  const items = Array.from(cart, ([sku, line]) => ({ sku, quantity: line.quantity }));
  const idempotencyKey = crypto.randomUUID();
  showDialog("Preparing checkout", element("p", "hint", "Checking prices and stock…"));
  try {
    await api("/api/v1/cart", { items });
    const { data } = await api(`/api/v1/${type}/prepare`, { conversation_id: conversationId, idempotency_key: idempotencyKey, items });
    renderQuote(type, idempotencyKey, data);
  } catch (error) {
    showDialog("Checkout unavailable", element("p", "", error.message), button("Back to cart", "outline", () => renderCart()));
  } finally {
    checkoutBusy = false;
  }
}

function renderQuote(type, idempotencyKey, quote) {
  const title = type === "orders" ? "Review demo order" : "Review demo reservation";
  const lines = quote.line_items.map((line) => {
    const row = element("div", "quote-line");
    row.append(element("span", "", `${line.quantity} × ${line.product_name}`), element("strong", "", price(line.line_total)));
    return row;
  });
  const actions = element("div", "dialog-actions");
  actions.append(
    button(type === "orders" ? "Confirm demo order" : "Confirm demo reservation", "primary", () => commit(type, idempotencyKey, quote)),
    button("Back to cart", "outline", () => renderCart()),
  );
  showDialog(title, ...lines, element("p", "total", `Total ${price(quote.total)}`),
    element("p", "hint", `Review by ${new Date(quote.expires_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}. Demo only · no payment`), actions);
}

async function commit(type, idempotencyKey, quote) {
  if (checkoutBusy || pendingOutcome) return;
  checkoutBusy = true;
  showDialog("Submitting confirmation", element("p", "hint", "Waiting for the backend result…"));
  try {
    const result = await api(`/api/v1/${type}/commit`, {
      conversation_id: conversationId, confirmation_id: quote.confirmation_id,
      idempotency_key: idempotencyKey, confirm: true,
    });
    if (result.status !== "COMMITTED" || !result.data?.id) throw new Error("The backend returned an incomplete result.");
    receipts.set(result.data.id, result.data);
    cart.clear();
    setCartCount();
    showDialog(type === "orders" ? "Demo order confirmed" : "Demo reservation confirmed",
      element("p", "", `Reference ${result.data.id}`), element("p", "total", price(result.data.total)),
      button("View orders", "primary", () => { dialog.close(); location.hash = "orders"; renderOrders(); }));
    browse();
  } catch (error) {
    const known = ["INSUFFICIENT_STOCK", "CONFIRMATION_EXPIRED", "EXPLICIT_CONFIRMATION_REQUIRED", "UNAUTHORIZED"].includes(error.code);
    pendingOutcome = !known;
    showDialog(known ? "Confirmation rejected" : "Confirmation status unknown",
      element("p", "", known ? error.message : "The app could not verify the result. Avoid submitting it again."),
      element("p", "hint", `Confirmation reference ${quote.confirmation_id}`));
  } finally {
    checkoutBusy = false;
  }
}

function renderOrders() {
  const rows = Array.from(receipts.values()).reverse().map((record) => {
    const card = element("article", "surface");
    card.append(element("h3", "", record.id.startsWith("res-") ? "Demo reservation" : "Demo order"),
      element("p", "", record.id), element("p", "", `${record.status} · ${price(record.total)}`));
    return card;
  });
  $("order-list").replaceChildren(...(rows.length ? rows : [element("p", "hint", "No confirmations in this tab yet.")]));
}

function transcript(speaker, text) {
  const row = element("p");
  row.append(element("b", "", `${speaker} · `), document.createTextNode(text));
  const log = $("transcript");
  log.append(row);
  log.hidden = false;
  log.scrollTop = log.scrollHeight;
}

async function ask(question) {
  const text = question.trim();
  if (!text) return;
  const messages = copy[$("language").value];
  transcript("You", text);
  if (/^(show |open |view )?(my )?cart[?.!]?$/i.test(text) || text === "కార్ట్") {
    transcript("CHARAN", messages.cart);
    renderCart();
    return;
  }
  const product = Array.from(catalog.values()).find((entry) =>
    [entry.name, entry.brand, entry.sku].some((term) => text.toLowerCase().includes(term.toLowerCase())));
  const budget = text.match(/(?:under|up to|below|₹)\s*₹?\s*(\d[\d,]*)/i);
  const broad = /\b(phones?|smartphones?|compare|products?)\b/i.test(text) || /ఫోన్లు|ఉత్పత్తులు/u.test(text);
  $("brand-filter").value = "";
  $("price-filter").value = "";
  if (budget) {
    const digits = budget[1].replaceAll(",", "");
    const filters = $("price-filter");
    if (!Array.from(filters.options).some((option) => option.value === digits)) {
      filters.add(new Option(`Up to ${price(digits)}`, digits));
    }
    filters.value = digits;
  }
  $("search-input").value = product ? product.brand : broad || budget ? "" : text;
  const count = await browse();
  if (count === null) return transcript("CHARAN", $("catalog-status").textContent);
  transcript("CHARAN", count === 0 ? messages.none : count > 1 ? `${messages.found(count)} ${messages.compare}` : messages.found(count));
}

function stopListening() {
  $("mic-label").textContent = "Start listening";
  $("mic").setAttribute("aria-pressed", "false");
  document.querySelector(".hero").classList.remove("listening");
  recognition = undefined;
}

function toggleMic() {
  if (recognition) {
    recognition.stop();
    return;
  }
  const BrowserSpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!BrowserSpeechRecognition) {
    $("voice-status").textContent = "Voice input is unavailable in this browser. Type your request below.";
    $("ask-input").focus();
    return;
  }
  const speech = new BrowserSpeechRecognition();
  speech.lang = $("language").value === "en" ? "en-IN" : "te-IN";
  speech.onstart = () => {
    $("mic-label").textContent = "Stop listening";
    $("mic").setAttribute("aria-pressed", "true");
    document.querySelector(".hero").classList.add("listening");
    $("voice-status").textContent = "Listening through your browser’s speech service…";
  };
  speech.onresult = (event) => {
    $("ask-input").value = event.results[0][0].transcript.slice(0, 100);
    $("voice-status").textContent = "Review the transcript, then select Ask.";
    $("ask-input").focus();
  };
  speech.onerror = () => { $("voice-status").textContent = "Voice input was interrupted or unavailable. You can type your request."; };
  speech.onnomatch = () => { $("voice-status").textContent = "Couldn’t understand that. Try again or type your request."; };
  speech.onend = () => {
    if (document.querySelector(".hero.listening") && $("voice-status").textContent.startsWith("Listening")) {
      $("voice-status").textContent = "Listening ended. Try again or type your request.";
    }
    stopListening();
  };
  try {
    recognition = speech;
    speech.start();
  } catch {
    stopListening();
    $("voice-status").textContent = "The microphone could not start. You can type your request.";
  }
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("ask-input").value;
  $("ask-input").value = "";
  ask(text);
});
$("search-form").addEventListener("submit", (event) => { event.preventDefault(); browse(); });
for (const id of ["brand-filter", "price-filter"]) $(id).addEventListener("change", browse);
$("clear-filters").addEventListener("click", () => {
  for (const id of ["search-input", "brand-filter", "price-filter"]) $(id).value = "";
  browse();
});
$("mic").addEventListener("click", toggleMic);
$("cart-open").addEventListener("click", renderCart);
$("dialog-close").addEventListener("click", () => { if (!checkoutBusy) dialog.close(); });
dialog.addEventListener("cancel", (event) => { if (checkoutBusy) event.preventDefault(); });
$("order-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("order-status").textContent = "Looking up order…";
  try {
    const { data } = await api(`/api/v1/orders/${encodeURIComponent($("order-id").value.trim())}`);
    receipts.set(data.id, data);
    renderOrders();
    $("order-status").textContent = "Order found.";
  } catch (error) {
    $("order-status").textContent = error.message;
  }
});
$("copy-support").addEventListener("click", async () => {
  const details = $("support-details").value.trim();
  if (!details) {
    $("support-status").textContent = "Add a short description first.";
    $("support-details").focus();
    return;
  }
  try {
    await navigator.clipboard.writeText(`CHARAN AI support summary\n${details}`);
    $("support-status").textContent = "Summary copied.";
  } catch {
    $("support-details").select();
    $("support-status").textContent = "Clipboard unavailable. Copy the selected text.";
  }
});
window.addEventListener("hashchange", navigate);
window.addEventListener("online", checkConnection);
window.addEventListener("offline", checkConnection);
navigate();
checkConnection();
browse();
