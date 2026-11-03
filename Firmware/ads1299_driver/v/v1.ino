// ================== 宏定义区 ==================

// ---------- 采样率配置 ----------
#define CONFIG1_REG  0x95              // 配置1：单片模式，500 SPS 采样率
#define CONFIG2_REG  0xC0              // 配置2：常规采样，无测试信号
#define CONFIG3_REG  0xE0              //右腿驱动(BIAS)未外接      
//#define CONFIG3_REG  0xEC              //右腿驱动(BIAS)外接

// ---------- 通道配置 ----------
#define CHnSET_REG   0x60              // 通道设置：增益 24x，普通电极输入

// 【不同点】原版为 0x20（开启 SRB1），现改为 0x00（关闭 SRB1）。
// 原因：你的原理图中所有通道的 N 端已经通过 0Ω 电阻硬接到了地，开启内部 SRB1 会造成地环路。
#define ENABLE_SRB1  0x00              
#define BIAS_SENSP   0xFF              // BIAS 正端全开
#define BIAS_SENSN   0xFF              // BIAS 负端全开

// ---------- 阻抗测量配置 ----------
#define LOFF_CONFIG   0x06             // 导联脱落：6nA 交流电流，31.2Hz 频率
#define LOFF_SENSP    0xFF             // 导联脱落正端全开

// 【不同点】原版为 0xFF，现改为 0x00。
// 原因：N 端硬件已接地，无需对 N 端进行阻抗注入测试。
#define LOFF_SENSN    0x00             

// ---------- 模式选择 ----------
#define MODE_CONTINUOUS_READ   1       // 模式1：正常连续采集
#define MODE_IMPEDANCE_MEASURE 2       // 模式2：阻抗/导联脱落测量
#define MODE_SELF_TEST         3       // 模式3：内部自检

// ================== 引脚定义 ==================

// 【不同点】原版使用 A3, SCK, MOSI 等宏定义，现全部强制写死为具体的 GPIO 数字。
// 原因：ESP32-S3 的 Arduino 核心库在处理 A0-A3 宏时，底层映射经常出错（比如 A0 映射到了只能输入的引脚），直接写数字最稳妥。
#define CS_PIN    4                    // 片选引脚 (对应板子上的 A3)
#define SCLK_PIN  7                    // SPI 时钟 (对应板子上的 D8)
#define MOSI_PIN  9                    // 主出从入 (对应板子上的 D10)
#define MISO_PIN  8                    // 主入从出 (对应板子上的 D9)
#define DRDY_PIN  1                    // 数据就绪 (对应板子上的 A0)
#define START_PIN 3                    // 启动转换 (对应板子上的 A2)
#define RESET_PIN 2                    // 重置引脚 (对应板子上的 A1)

// ================== 命令定义 ==================
#define WAKEUP  0x02                   // 唤醒芯片
#define STANDBY 0x04                   // 进入待机模式
#define RESET   0x06                   // 重置芯片
#define START   0x08                   // 开始数据转换
#define STOP    0x0A                   // 停止数据转换
#define RDATAC  0x10                   // 连续读取数据
#define SDATAC  0x11                   // 停止连续读取数据
#define RDATA   0x12                   // 读取数据
#define RREG    0x20                   // 读取寄存器
#define WREG    0x40                   // 写寄存器

// ================== 全局变量 ==================
// 【删除点】删除了原版的 volatile bool dataReady = false; （因为不再使用中断）
int currentMode = MODE_CONTINUOUS_READ; // 保存当前工作模式
double channelDataBuffer[9];           // 数据缓冲区：0=状态字，1~8=通道电压值

// 用于控制打印频率的变量，解决串口阻塞问题
unsigned long lastPrintTime = 0;        // 记录上一次打印的时间戳
const int PRINT_INTERVAL = 500;         // 打印间隔 500 毫秒（即每秒打印 2 次）

// ================== 函数声明 ==================
void initADS1299();                    // 初始化函数
void startContinuousReadMode();        // 模式1配置
void startImpedanceMeasurementMode();  // 模式2配置
void startSelfTestMode();              // 模式3配置
void readData();                       // 只负责高速读取并解析数据
void printData();                      // 只负责低频格式化打印
void sendCommand(byte cmd);            // 发送单字节命令
void writeRegister(byte reg, byte value); // 写寄存器
byte readRegister(byte reg);           // 读寄存器
void getDeviceID();                    // 读设备ID
byte softTransfer(byte data);          // 【新增】纯软件模拟 SPI 核心函数
// ================== setup ==================
void setup() {                         
  Serial.begin(115200);                // 初始化串口
  delay(1000);                         // 延时等待串口稳定
  Serial.println("\n>>> ADS1299 软件 SPI 驱动 <<<"); 

  // 初始化引脚模式
  pinMode(CS_PIN, OUTPUT);             
  pinMode(SCLK_PIN, OUTPUT);           
  pinMode(MOSI_PIN, OUTPUT);           
  pinMode(MISO_PIN, INPUT);            
  pinMode(DRDY_PIN, INPUT);            
  pinMode(START_PIN, OUTPUT);          
  pinMode(RESET_PIN, OUTPUT);          

  // 【不同点】原版 digitalWrite(CS_PIN, LOW)，现改为 HIGH。
  // 原因：SPI 规范要求空闲时 CS 片选必须保持高电平。
  digitalWrite(CS_PIN, HIGH);          
  digitalWrite(START_PIN, LOW);        // START 拉低，通过软件命令启动
  digitalWrite(SCLK_PIN, LOW);         // 时钟空闲拉低，符合 SPI 模式 1
  digitalWrite(RESET_PIN, HIGH);       

  // 【不同点】强化了复位时序
  digitalWrite(RESET_PIN, LOW);        // 手动拉低复位
  delay(50);                           // 保持 50ms (原版为10ms，加长更稳)
  digitalWrite(RESET_PIN, HIGH);       // 再次拉高唤醒
  delay(500);                          // 必须等 500ms 让内部基准电压完全建立

  // 【新增】极其关键：在读取 ID 或写寄存器前，必须先发 SDATAC 退出连续读取模式。
  sendCommand(SDATAC);                 
  delay(10);                           

  getDeviceID();                       // 读取并打印设备 ID
  initADS1299();                       // 初始化寄存器配置

  // 【删除点】彻底删除了原版的 attachInterrupt(...) 外部中断配置。
  // 原因：ESP32 在中断里做 SPI 通信极易引发看门狗复位死机。
  Serial.println("ADS1299 初始化完成"); 
}                                      

// ================== loop ==================
void loop() {                          
  // 1. 串口命令切换模式
  if (Serial.available()) {            
    char cmd = Serial.read();          
    if (cmd == '1') {                  
      currentMode = MODE_CONTINUOUS_READ; 
      startContinuousReadMode();       
    } else if (cmd == '2') {           
      currentMode = MODE_IMPEDANCE_MEASURE; 
      startImpedanceMeasurementMode(); 
    } else if (cmd == '3') {           
      currentMode = MODE_SELF_TEST;    
      startSelfTestMode();             
    }                                  
  }                                    

  // 2. 【不同点】改为轮询 DRDY 引脚。
  // 只要有数据就立刻读取（保证不漏帧）。彻底替代了原版的中断。
  if (digitalRead(DRDY_PIN) == LOW) {  
    readData();                        
  }                                    

  // 3. 【新增】利用 millis() 定时器控制串口打印频率，防止缓冲区撑爆。
  if (millis() - lastPrintTime >= PRINT_INTERVAL) {
    lastPrintTime = millis();          // 更新最后一次打印时间
    printData();                       // 执行打印
  }
} 

// ================== 模式配置 ==================
void startContinuousReadMode() {       
  // 【不同点】去掉了原版的 sendCommand(RESET); delay(100);
  // 原因：频繁复位会导致基准电压震荡，只发 SDATAC 停止读取即可安全配置。
  sendCommand(SDATAC);                 
  writeRegister(0x01, CONFIG1_REG);    
  writeRegister(0x02, CONFIG2_REG);    
  writeRegister(0x03, CONFIG3_REG);    
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); 
  writeRegister(0x0D, BIAS_SENSP);     
  writeRegister(0x0E, BIAS_SENSN);     
  writeRegister(0x15, ENABLE_SRB1);    
  
  writeRegister(0x04, 0x00);           // 关闭导联脱落
  writeRegister(0x0F, 0x00);           
  writeRegister(0x10, 0x00);           

  sendCommand(START);                  // 启动转换
  sendCommand(RDATAC);                 // 进入连续读取
  Serial.println("连续采集模式已启用");       
}                                      

void startImpedanceMeasurementMode() { 
  sendCommand(SDATAC);                 // 【不同点】同上，去掉了 RESET
  writeRegister(0x04, LOFF_CONFIG);    // 6nA 电流，31.2Hz
  writeRegister(0x0F, LOFF_SENSP);     // 开启正端注入
  writeRegister(0x10, LOFF_SENSN);     // 开启负端注入
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); 
  sendCommand(START);                  
  sendCommand(RDATAC);                 
  Serial.println("阻抗测量模式已启用"); 
}                                      

void startSelfTestMode() {             
  sendCommand(SDATAC);                 // 【不同点】同上，去掉了 RESET
  writeRegister(0x01, 0x95);           // 500 SPS
  writeRegister(0x02, 0xD1);           // 开启内部测试信号
  writeRegister(0x03, CONFIG3_REG);    
  // CH1~8 设为 MUX=101(测试信号), 增益24
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, 0x65); 
  sendCommand(START);                  
  sendCommand(RDATAC);                 
  Serial.println("自检模式已启用");     
}                                      

// ================== 初始化 ==================
void initADS1299() {                   
  sendCommand(SDATAC);                 
  writeRegister(0x01, CONFIG1_REG);    
  writeRegister(0x02, CONFIG2_REG);    
  writeRegister(0x03, CONFIG3_REG);    
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); 
  writeRegister(0x0D, BIAS_SENSP);     
  writeRegister(0x0E, BIAS_SENSN);     
  writeRegister(0x15, ENABLE_SRB1);    

  writeRegister(0x04, 0x00);           
  writeRegister(0x0F, 0x00);           
  writeRegister(0x10, 0x00);           

  sendCommand(START);                  
  sendCommand(RDATAC);                 
}                                      

// ================== 数据读取与打印 ==================

// 1. 只负责读取并解析数据
void readData() {              
  // 【新增】关键防死锁保护：如果 DRDY 一直是低，说明读太快了或总线异常，死等它变高。
  // 彻底解决原版可能出现的无限刷屏 0.0018 垃圾数据的问题。
  while(digitalRead(DRDY_PIN) == LOW); 
  
  byte data[27];                       // 1字节状态 + 8通道 * 3字节 = 27 字节
  digitalWrite(CS_PIN, LOW);           // 拉低片选
  for (int i = 0; i < 27; i++) data[i] = softTransfer(0x00); // 【不同点】改用软件 SPI 读取
  digitalWrite(CS_PIN, HIGH);          // 拉高片选

  // 通道数据解析
  for (int i = 0; i < 8; i++) {        
    long raw = ((long)data[3*i+3] << 16) | ((long)data[3*i+4] << 8) | data[3*i+5]; 
    if (raw & 0x800000) raw |= 0xFF000000; // 符号扩展
    double vPerLSB = 4.5 / (24.0 * 8388608.0); // 换算电压
    channelDataBuffer[i+1] = (double)raw * vPerLSB; 
  }                                      
}

// 2. 只负责打印（受定时器控制，降低频率）
void printData() {
  Serial.print("channel:");          
  for (int i = 1; i <= 8; i++) {     
    Serial.print(channelDataBuffer[i], 6); // 保留 6 位小数
    if (i < 8) Serial.print(",");    
  }                                  
  Serial.println();                  
}                               

// ================== 底层 SPI 操作 ==================
// 【修改点】彻底废除 SPI.transfer，用软件模拟重写底层函数。

// 软件模拟 SPI 发送/接收一个字节 (SPI 模式 1：空闲低电平，上升沿采样)
byte softTransfer(byte data) {
  byte recv = 0;                       // 用于存储读到的字节
  for (int i = 7; i >= 0; i--) {       // 从最高位开始循环 8 次
    if (data & (1 << i)) digitalWrite(MOSI_PIN, HIGH); // 准备发送位
    else digitalWrite(MOSI_PIN, LOW);
    delayMicroseconds(1);              // 延时 1 微秒，确保信号稳定
    
    digitalWrite(SCLK_PIN, HIGH);      // 拉高时钟，产生上升沿
    delayMicroseconds(1);
    
    if (digitalRead(MISO_PIN) == HIGH) recv |= (1 << i); // 在上升沿读取数据
    
    digitalWrite(SCLK_PIN, LOW);       // 拉低时钟
    delayMicroseconds(1);
  }
  return recv;                         // 返回读到的数据
}

void sendCommand(byte cmd) {             
  digitalWrite(CS_PIN, LOW);             
  softTransfer(cmd);                     // 【不同点】使用 softTransfer 替换 SPI.transfer
  digitalWrite(CS_PIN, HIGH);            
}                                        

void writeRegister(byte reg, byte value) { 
  digitalWrite(CS_PIN, LOW);             
  softTransfer(WREG | reg);              // 【不同点】使用 softTransfer
  softTransfer(0x00);                    
  softTransfer(value);                   
  digitalWrite(CS_PIN, HIGH);            
}                                        

byte readRegister(byte reg) {            
  digitalWrite(CS_PIN, LOW);             
  softTransfer(RREG | reg);              // 【不同点】使用 softTransfer
  softTransfer(0x00);                    
  byte val = softTransfer(0x00);         
  digitalWrite(CS_PIN, HIGH);            
  return val;                            
}                                        

void getDeviceID() {                     
  // 【不同点】此处不再需要 SPI.transfer(SDATAC)，因为在 setup 里已经统一发过了。
  byte id = readRegister(0x00);          // 直接调用读寄存器函数
  Serial.print("Device ID: 0b");         
  Serial.println(id, BIN);               
}