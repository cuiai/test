const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');

const server = http.createServer((req, res) => {
    // 处理API代理请求
    if (req.url.startsWith('/api/weather/')) {
        const cityCode = req.url.split('/').pop();
        const weatherUrl = `http://t.weather.itboy.net/api/weather/city/${cityCode}`;
        
        console.log('代理请求:', weatherUrl);
        
        // 发送请求到天气API
        const proxyReq = http.get(weatherUrl, (proxyRes) => {
            // 设置CORS头
            res.setHeader('Access-Control-Allow-Origin', '*');
            res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
            res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
            
            // 转发响应
            res.writeHead(proxyRes.statusCode, proxyRes.headers);
            proxyRes.pipe(res);
        });
        
        proxyReq.on('error', (error) => {
            console.error('代理请求错误:', error);
            res.writeHead(500);
            res.end('代理请求失败');
        });
    } else {
        // 处理静态文件请求
        let filePath = req.url === '/' ? '/weather_page.html' : req.url;
        filePath = path.join(__dirname, filePath);
        
        const extname = path.extname(filePath);
        const contentType = {
            '.html': 'text/html',
            '.js': 'text/javascript',
            '.css': 'text/css'
        }[extname] || 'application/octet-stream';
        
        fs.readFile(filePath, (err, content) => {
            if (err) {
                if (err.code === 'ENOENT') {
                    res.writeHead(404, { 'Content-Type': 'text/html' });
                    res.end('<h1>404 Not Found</h1>');
                } else {
                    res.writeHead(500);
                    res.end(`Server Error: ${err.code}`);
                }
            } else {
                res.writeHead(200, { 'Content-Type': contentType });
                res.end(content, 'utf-8');
            }
        });
    }
});

const PORT = 8080;
server.listen(PORT, () => {
    console.log(`Weather app proxy server running at http://localhost:${PORT}/`);
});
