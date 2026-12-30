function filterNav(q){q=q.toLowerCase();document.querySelectorAll('nav.side a.link').forEach(a=>{a.style.display=a.textContent.toLowerCase().includes(q)?'block':'none';});}
function toggleTheme(){document.body.classList.toggle('light');localStorage.setItem('theme',document.body.classList.contains('light')?'light':'dark');}
if(localStorage.getItem('theme')==='light')document.body.classList.add('light');
document.addEventListener('click',e=>{if(!e.target.classList.contains('copy'))return;const code=e.target.parentElement.querySelector('code');navigator.clipboard.writeText(code.textContent);e.target.textContent='copied';setTimeout(()=>e.target.textContent='copy',1200);});
