<h2 id="honors">Honors &amp; Scholarships</h2>

<div class="awards">
  {% for honor in site.data.honors.main %}
  <div class="award-row">
    <div class="award-content">
      <div class="award-title">{{ honor.title }}</div>
      {% if honor.description %}<div class="award-challenge">{{ honor.description }}</div>{% endif %}
      <div class="award-meta">{{ honor.issuer }} &middot; {{ honor.date }}</div>
    </div>
  </div>
  {% endfor %}
</div>
