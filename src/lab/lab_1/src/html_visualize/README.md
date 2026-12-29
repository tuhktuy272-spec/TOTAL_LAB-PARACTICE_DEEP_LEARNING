<h1 align="center">🎨 lab_1 / src / html_visualize</h1>

<p align="center">
  <img src="https://img.shields.io/badge/HTML%20tables-themed-16324F?style=flat-square" alt="HTML tables" />
  <img src="https://img.shields.io/badge/CSS-scoped%20to%20.lab1--table-264DE4?style=flat-square&logo=css3&logoColor=white" alt="CSS" />
  <img src="https://img.shields.io/badge/pytest-passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
</p>

<hr />

<h2>🎯 Thư mục này làm gì?</h2>
<p>Dựng phần trình bày dạng bảng HTML cho notebook Deep Learning Lab 1: escape an toàn và hiển thị trạng thái có màu kèm nhãn chữ. Tách khỏi logic huấn luyện để notebook chỉ cần gọi <code>tables.render_table(...)</code>.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Trách nhiệm</th></tr></thead>
  <tbody>
    <tr><td><code>tables.py</code></td><td><code>load_theme_css()</code> đọc <code>theme.css</code>; <code>render_table(title, columns, rows)</code> dựng bảng HTML thoát ký tự an toàn kèm badge trạng thái.</td></tr>
    <tr><td><code>theme.css</code></td><td>Style giới hạn hoàn toàn trong <code>.lab1-table</code> và <code>.lab1-table-scroll</code>; không ảnh hưởng phần còn lại của notebook.</td></tr>
  </tbody>
</table>

<h2>🔍 Nguyên tắc</h2>
<ul>
  <li>Mọi giá trị đưa vào HTML đều qua <code>html.escape</code>.</li>
  <li>CSS phạm vi hẹp, không tải font hay tài nguyên mạng.</li>
  <li>Unit test nằm tại <a href="../__tests__/test_visuals.py">../__tests__/test_visuals.py</a>.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · html_visualize</em></p>
