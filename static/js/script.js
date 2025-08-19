    const form = document.getElementById('predictForm');
    form.addEventListener('submit', async e => {
      e.preventDefault();
      const formData = new FormData(form);
      const response = await fetch('/predict', {
        method: 'POST',
        body: formData
      });
      const data = await response.json();
      document.getElementById('result').innerText = data.error ? data.error : `${data.prediction} (probability: ${data.probability.toFixed(2)})`;
    });