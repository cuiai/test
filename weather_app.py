import requests
import json
import datetime
import random

# 城市名称到城市ID的映射（部分常用城市）
CITY_CODES = {
    '北京': '101010100',
    '上海': '101020100',
    '天津': '101030100',
    '重庆': '101040100',
    '哈尔滨': '101050101',
    '长春': '101060101',
    '沈阳': '101070101',
    '呼和浩特': '101080101',
    '石家庄': '101090101',
    '太原': '101100101',
    '西安': '101110101',
    '济南': '101120101',
    '郑州': '101180101',
    '南京': '101190101',
    '合肥': '101220101',
    '杭州': '101210101',
    '南昌': '101240101',
    '武汉': '101200101',
    '长沙': '101250101',
    '成都': '101270101',
    '贵阳': '101260101',
    '昆明': '101290101',
    '南宁': '101300101',
    '广州': '101280101',
    '福州': '101230101',
    '台北': '101340101',
    '香港': '101320101',
    '澳门': '101330101',
    '深圳': '101280601',
    '厦门': '101230201',
    '青岛': '101120201',
    '大连': '101070201',
    '苏州': '101190401',
    '无锡': '101190201',
    '宁波': '101210401',
    '温州': '101210601',
    '佛山': '101280800',
    '东莞': '101281601',
    '中山': '101281701',
    '珠海': '101280702',
    '海口': '101310101',
    '三亚': '101310201',
    '拉萨': '101140101',
    '乌鲁木齐': '101130101',
    '银川': '101170101',
    '西宁': '101150101',
    '兰州': '101160101',
    '唐山': '101090301',
    '秦皇岛': '101091101',
    '保定': '101090201',
    '沧州': '101090601',
    '邯郸': '101090401',
    '扬州': '101190601',
    '徐州': '101190801',
    '镇江': '101190301',
    '南通': '101190701',
    '常州': '101191101',
    '连云港': '101191001',
    '淮安': '101190901',
    '泰州': '101190501',
    '盐城': '101191101',
    '宿迁': '101191301',
    '芜湖': '101220301',
    '蚌埠': '101220201',
    '淮南': '101220401',
    '马鞍山': '101220501',
    '安庆': '101220601',
    '阜阳': '101220801',
    '亳州': '101220901',
    '滁州': '101221001',
    '六安': '101221201',
    '池州': '101221301',
    '宣城': '101221401',
    '莆田': '101230401',
    '泉州': '101230501',
    '漳州': '101230601',
    '龙岩': '101230701',
    '三明': '101230801',
    '南平': '101230901',
    '宁德': '101231001',
    '景德镇': '101240201',
    '九江': '101240301',
    '赣州': '101240601',
    '吉安': '101240701',
    '宜春': '101240801',
    '抚州': '101240901',
    '上饶': '101241001',
    '新余': '101241101',
    '鹰潭': '101241201',
    '株洲': '101250301',
    '湘潭': '101250201',
    '衡阳': '101250401',
    '邵阳': '101250501',
    '岳阳': '101250601',
    '常德': '101250701',
    '张家界': '101250801',
    '益阳': '101250901',
    '郴州': '101251001',
    '永州': '101251101',
    '怀化': '101251201',
    '娄底': '101251301',
    '湘西': '101251401',
    '襄阳': '101200201',
    '宜昌': '101200401',
    '黄石': '101200501',
    '十堰': '101200601',
    '鄂州': '101200701',
    '荆门': '101200801',
    '孝感': '101200901',
    '荆州': '101201001',
    '黄冈': '101201101',
    '咸宁': '101201201',
    '随州': '101201301',
    '恩施': '101201401',
    '仙桃': '101201501',
    '潜江': '101201601',
    '天门': '101201701',
    '神农架': '101201801',
    '自贡': '101270301',
    '攀枝花': '101270201',
    '泸州': '101271001',
    '德阳': '101271201',
    '绵阳': '101270401',
    '广元': '101270501',
    '遂宁': '101270601',
    '内江': '101270701',
    '乐山': '101270801',
    '南充': '101270901',
    '眉山': '101271401',
    '宜宾': '101271101',
    '广安': '101271301',
    '达州': '101271501',
    '雅安': '101271601',
    '巴中': '101271701',
    '资阳': '101271801',
    '阿坝': '101271901',
    '甘孜': '101272001',
    '凉山': '101272101',
}

# 天气图标映射
weather_icons = {
    '晴': '☀️',
    '多云': '☁️',
    '阴': '☁️',
    '雨': '🌧️',
    '小雨': '🌧️',
    '中雨': '🌧️',
    '大雨': '🌧️',
    '暴雨': '⛈️',
    '雷阵雨': '⛈️',
    '阵雨': '🌧️',
    '雪': '❄️',
    '小雪': '❄️',
    '中雪': '❄️',
    '大雪': '❄️',
    '暴雪': '❄️',
    '雾': '🌫️',
    '雾霾': '🌫️',
    '霾': '🌫️',
    '沙尘暴': '🌪️',
    '浮尘': '🌫️',
    '扬沙': '🌫️',
    '强沙尘暴': '🌪️',
    '冻雨': '🌧️',
    '雨夹雪': '🌧️',
    '阵雪': '❄️',
    '雷暴': '⛈️',
    '冰雹': '🧊',
    '霜': '❄️',
    '大风': '💨',
    '高温': '🔥',
    '寒冷': '🥶',
}

def get_weather_from_api(city):
    """从sojson天气API获取天气数据"""
    base_url = "http://t.weather.itboy.net/api/weather/city/"
    
    # 获取城市代码
    city_code = CITY_CODES.get(city)
    if not city_code:
        # 尝试模糊匹配
        for name in CITY_CODES:
            if city in name or name in city:
                city_code = CITY_CODES[name]
                break
    
    if not city_code:
        print(f"未找到城市'{city}'的城市代码，请检查城市名称是否正确")
        return None
    
    try:
        # 发送请求
        url = base_url + city_code
        print(f"请求URL: {url}")
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        # 解析响应数据
        data = response.json()
        
        # 检查API返回状态
        if data.get('status') != 200:
            print(f"API返回错误: {data.get('message', '未知错误')}")
            return None
        
        # 提取天气信息
        weather_data = data.get('data', {})
        forecasts = []
        
        # 获取今天和未来几天的预报
        yesterday = weather_data.get('yesterday', {})
        forecast_list = weather_data.get('forecast', [])
        
        # 处理昨天的数据
        if yesterday:
            forecasts.append({
                'date': yesterday.get('date', ''),
                'weather': yesterday.get('type', ''),
                'temp_low': yesterday.get('low', '').replace('低温 ', '').replace('℃', ''),
                'temp_high': yesterday.get('high', '').replace('高温 ', '').replace('℃', ''),
                'wendu': weather_data.get('wendu', ''),
                'description': yesterday.get('type', ''),
            })
        
        # 处理未来几天的预报
        for forecast in forecast_list:
            forecasts.append({
                'date': forecast.get('date', ''),
                'weather': forecast.get('type', ''),
                'temp_low': forecast.get('low', '').replace('低温 ', '').replace('℃', ''),
                'temp_high': forecast.get('high', '').replace('高温 ', '').replace('℃', ''),
                'wendu': weather_data.get('wendu', ''),
                'description': forecast.get('type', ''),
            })
        
        return forecasts, weather_data
        
    except requests.exceptions.RequestException as e:
        print(f"API请求失败: {e}")
        return None
    except (KeyError, json.JSONDecodeError) as e:
        print(f"数据解析错误: {e}")
        return None
    except Exception as e:
        print(f"发生错误: {e}")
        return None

def generate_mock_weather(city):
    """生成模拟天气数据（用于演示）"""
    daily_forecasts = []
    base_date = datetime.datetime.now()
    
    # 根据城市名称生成一个固定的随机种子
    random.seed(city)
    base_temp = random.randint(5, 25)
    
    weather_types_list = ['晴', '多云', '阴', '雨', '雪', '雾']
    
    for i in range(7):
        forecast_date = base_date + datetime.timedelta(days=i)
        
        weather_type = random.choice(weather_types_list)
        
        if weather_type == '雪':
            temp_min = base_temp - random.randint(5, 10)
            temp_max = base_temp - random.randint(0, 5)
        elif weather_type == '晴':
            temp_min = base_temp + random.randint(0, 5)
            temp_max = base_temp + random.randint(5, 10)
        else:
            temp_min = base_temp + random.randint(-3, 2)
            temp_max = base_temp + random.randint(3, 8)
        
        daily_forecasts.append({
            'date': forecast_date.strftime('%Y-%m-%d'),
            'weather': weather_type,
            'temp_low': temp_min,
            'temp_high': temp_max,
            'wendu': (temp_min + temp_max) // 2,
            'description': weather_type
        })
    
    return daily_forecasts, {'wendu': base_temp}

def display_weather(forecasts, city, weather_data=None):
    if not forecasts:
        print("无法获取天气数据")
        return
    
    # 显示当前温度（如果有）
    if weather_data:
        wendu = weather_data.get('wendu', '')
        if wendu:
            print(f"\n当前温度: {wendu}°C")
    
    print(f"\n{city}天气预报:")
    print("=" * 70)
    
    for forecast in forecasts:
        # 获取天气图标
        icon = weather_icons.get(forecast.get('weather', ''), '🌤️')
        
        # 打印天气信息
        date_str = forecast.get('date', '')
        weather_type = forecast.get('weather', '')
        
        print(f"\n日期: {date_str} {icon} {weather_type}")
        
        # 打印温度
        temp_low = forecast.get('temp_low', '')
        temp_high = forecast.get('temp_high', '')
        
        if temp_low and temp_high:
            print(f"温度: {temp_low}°C ~ {temp_high}°C")
    
    print("\n" + "=" * 70)

def get_weather(city):
    """获取天气数据，优先使用API，失败时使用模拟数据"""
    print(f"\n正在查询{city}的天气...")
    
    # 首先尝试从API获取数据
    result = get_weather_from_api(city)
    
    # 如果API请求失败，使用模拟数据
    if result is None:
        print("注意：API请求失败，使用模拟数据展示")
        forecasts, weather_data = generate_mock_weather(city)
    else:
        forecasts, weather_data = result
    
    return forecasts, weather_data

def main():
    print("=" * 50)
    print("       天气查询应用")
    print("=" * 50)
    print("数据来源: sojson天气API")
    print("支持城市: 全国主要城市")
    print("=" * 50)
    
    # 打印支持的城市列表
    print("\n支持查询的城市（部分）:")
    cities_list = list(CITY_CODES.keys())[:20]
    print(", ".join(cities_list))
    print("...")
    
    while True:
        city = input("\n请输入城市名称（输入'退出'结束程序）: ")
        
        if city == '退出':
            break
        
        if not city.strip():
            print("城市名称不能为空，请重新输入")
            continue
        
        forecasts, weather_data = get_weather(city)
        display_weather(forecasts, city, weather_data)

if __name__ == "__main__":
    main()
