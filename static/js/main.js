const socket = io();
let SYMBOL = document.querySelector('h1').innerText.split(' ')[1];

// Chart.js setup
const ctx   = document.getElementById('chart').getContext('2d');
const data  = { labels: [], datasets: [{ label: SYMBOL, data: [] }] };
const config = { type: 'line', data, options: { animation: false } };
const chart  = new Chart(ctx, config);

// show/hide price input based on type
function togglePriceField(prefix) {
  const type = document.getElementById(`${prefix}-type`).value;
  const field = document.getElementById(`${prefix}-price-field`);
  // only show price for limit, stop_limit, trailing_stop
  if (['limit','stop_limit','trailing_stop'].includes(type)) {
    field.style.display = 'block';
  } else {
    field.style.display = 'none';
  }
}

// init toggle
['buy','sell'].forEach(prefix => {
  togglePriceField(prefix);
  document.getElementById(`${prefix}-type`)
          .addEventListener('change',()=>togglePriceField(prefix));
});

// on live tick
socket.on('trade_update', tick => {
  data.labels.push(tick.t);
  data.datasets[0].data.push(tick.p);
  if (data.labels.length>100) {
    data.labels.shift();
    data.datasets[0].data.shift();
  }
  chart.update('none');
});

// handle order responses
socket.on('order_response', res => {
  const el = document.getElementById(`${res.side}-status`);
  if (res.status==='ok') el.innerText = `✅ Order ${res.side} placed: ${res.order_id}`;
  else el.innerText = `❌ ${res.side} error: ${res.error}`;
});

// generic place order
function placeOrder(prefix, side) {
  const type  = document.getElementById(`${prefix}-type`).value;
  const qty   = Number(document.getElementById(`${prefix}-qty`).value);
  const payload = { side: side.toUpperCase(), type, qty };

  if (['limit','stop_limit','trailing_stop'].includes(type)) {
    const price = parseFloat(document.getElementById(`${prefix}-price`).value);
    if (!price || price<=0) {
      return alert('Enter a valid price');
    }
    payload.price = price;
  }

  socket.emit('place_limit_order', payload);
}

// wire up buttons
document.getElementById('buy-btn')
        .addEventListener('click', ()=>placeOrder('buy','buy'));
document.getElementById('sell-btn')
        .addEventListener('click', ()=>placeOrder('sell','sell'));
