// ================== 引脚定义 ==================
// 强制写死 GPIO 数字，避开 ESP32-S3 宏冲突
#define CS_PIN    4   // 对应板子上的 A3
#define SCLK_PIN  7   // 对应板子上的 D8
#define MOSI_PIN  9   // 对应板子上的 D10
#define MISO_PIN  8   // 对应板子上的 D9
#define DRDY_PIN  1   // 对应板子上的 A0
#define START_PIN 3   // 对应板子上的 A2
#define RESET_PIN 2   // 对应板子上的 A1

// ================== 寄存器与命令 ==================
#define CONFIG1_REG  0x95  // 500 SPS
#define CONFIG2_REG  0xC0  // 正常模式
#define CONFIG3_REG  0xE0  // 内部参考，关闭右腿驱动 (适配悬空板)
#define CHnSET_REG   0x60  // 增益24，正常电极输入

#define WAKEUP  0x02
#define STANDBY 0x04
#define RESET   0x06
#define START   0x08
#define STOP    0x0A
#define RDATAC  0x10
#define SDATAC  0x11
#define RDATA   0x12
#define RREG    0x20
#define WREG    0x40

// ================== 模式选择 ==================
#define MODE_CONTINUOUS_READ   1
#define MODE_IMPEDANCE_MEASURE 2
#define MODE_SELF_TEST         3

// ================== 数据结构体（二进制打包） ==================
// 使用 #pragma pack(push, 1) 确保结构体按 1 字节对齐，防止编译器插入填充字节
#pragma pack(push, 1)
struct DataFrame {
  uint8_t header[2]; // 包头 0xAA 0x55
  float ch[8];       // 8个通道的电压值 (每个4字节，共32字节)
  uint8_t tail;      // 包尾 0x5A
};
#pragma pack(pop)

// ================== 全局变量 ==================
int currentMode = MODE_CONTINUOUS_READ; 
DataFrame txFrame; // 实例化发送帧

// ================== 函数声明 ==================
void initADS1299();
void startContinuousReadMode();
void startImpedanceMeasurementMode();
void startSelfTestMode();
void readAndSendData();  // 读取并通过串口全速发送
void sendCommand(byte cmd);
void writeRegister(byte reg, byte value);
byte readRegister(byte reg);
void getDeviceID();
byte softTransfer(byte data);          

// ================== setup ==================
void setup() {                         
  // 【核心改动】波特率提升至 921600，匹配上位机
  Serial.begin(921600);                
  delay(1000);                         
  Serial.println("\n>>> ADS1299 二进制上位机传输模式 <<<"); 

  pinMode(CS_PIN, OUTPUT);             
  pinMode(SCLK_PIN, OUTPUT);           
  pinMode(MOSI_PIN, OUTPUT);           
  pinMode(MISO_PIN, INPUT);            
  pinMode(DRDY_PIN, INPUT);            
  pinMode(START_PIN, OUTPUT);          
  pinMode(RESET_PIN, OUTPUT);          

  digitalWrite(CS_PIN, HIGH);          
  digitalWrite(START_PIN, LOW);        
  digitalWrite(SCLK_PIN, LOW);         
  digitalWrite(RESET_PIN, HIGH);       

  // 硬件复位时序
  digitalWrite(RESET_PIN, LOW);        
  delay(50);                           
  digitalWrite(RESET_PIN, HIGH);       
  delay(500);                          

  // 退出连续读取模式
  sendCommand(SDATAC);                 
  delay(10);                           

  getDeviceID();                       
  initADS1299();                       

  // 初始化包头包尾
  txFrame.header[0] = 0xAA;
  txFrame.header[1] = 0x55;
  txFrame.tail = 0x5A;

  Serial.println("ADS1299 初始化完成，准备发射数据..."); 
}                                      

// ================== loop ==================
void loop() {                          
  // 串口命令切换模式 (在 Python 脚本里也可以发指令)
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

  // 轮询 DRDY，低电平表示有新数据，立刻读取并打包发送
  if (digitalRead(DRDY_PIN) == LOW) {  
    readAndSendData();                        
  }                                    
}                                      

// ================== 模式配置 ==================
void startContinuousReadMode() {       
  sendCommand(SDATAC);                 
  writeRegister(0x01, CONFIG1_REG);    
  writeRegister(0x02, CONFIG2_REG);    
  writeRegister(0x03, CONFIG3_REG);    
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); 
  writeRegister(0x15, 0x00);           // 关闭 SRB1

  writeRegister(0x04, 0x00);           // 关导联
  writeRegister(0x0F, 0x00);           
  writeRegister(0x10, 0x00);           

  sendCommand(START);                  
  sendCommand(RDATAC);                 
}                                      

void startImpedanceMeasurementMode() { 
  sendCommand(SDATAC);                 
  writeRegister(0x04, 0x06);           // 6nA 交流激励
  writeRegister(0x0F, 0xFF);           
  writeRegister(0x10, 0x00);           
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); 
  sendCommand(START);                  
  sendCommand(RDATAC);                 
}                                      

void startSelfTestMode() {             
  sendCommand(SDATAC);                 
  writeRegister(0x01, 0x95);           
  writeRegister(0x02, 0xD1);           // 开启测试信号
  writeRegister(0x03, CONFIG3_REG);    
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, 0x65); 
  sendCommand(START);                  
  sendCommand(RDATAC);                 
}                                      

// ================== 初始化 ==================
void initADS1299() {                   
  sendCommand(SDATAC);                 
  writeRegister(0x01, CONFIG1_REG);    
  writeRegister(0x02, CONFIG2_REG);    
  writeRegister(0x03, CONFIG3_REG);    
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); 
  writeRegister(0x15, 0x00);           

  writeRegister(0x04, 0x00);           
  writeRegister(0x0F, 0x00);           
  writeRegister(0x10, 0x00);           

  sendCommand(START);                  
  sendCommand(RDATAC);                 
}                                      

// ================== 数据读取与发送 ==================
// 【核心修改】读取后不再打印文本，而是打包成二进制流发送
void readAndSendData() {              
  while(digitalRead(DRDY_PIN) == LOW); // 防止重复读取
  
  byte data[27];                       
  digitalWrite(CS_PIN, LOW);           
  for (int i = 0; i < 27; i++) data[i] = softTransfer(0x00); 
  digitalWrite(CS_PIN, HIGH);          

  for (int i = 0; i < 8; i++) {        
    long raw = ((long)data[3*i+3] << 16) | ((long)data[3*i+4] << 8) | data[3*i+5]; 
    if (raw & 0x800000) raw |= 0xFF000000; 
    
    // 计算电压值 (float格式)
    float vPerLSB = 4.5f / (24.0f * 8388608.0f); 
    // 存入结构体数组中
    txFrame.ch[i] = (float)raw * vPerLSB; 
  }                                      

  // 直接发送 35 字节的二进制数据块（绕过 Serial.print，光速传输）
  Serial.write((uint8_t*)&txFrame, sizeof(txFrame));
}

// ================== 底层 SPI 操作 ==================
byte softTransfer(byte data) {
  byte recv = 0;                       
  for (int i = 7; i >= 0; i--) {       
    if (data & (1 << i)) digitalWrite(MOSI_PIN, HIGH); 
    else digitalWrite(MOSI_PIN, LOW);
    delayMicroseconds(1);              
    
    digitalWrite(SCLK_PIN, HIGH);      
    delayMicroseconds(1);
    
    if (digitalRead(MISO_PIN) == HIGH) recv |= (1 << i); 
    
    digitalWrite(SCLK_PIN, LOW);       
    delayMicroseconds(1);
  }
  return recv;                         
}

void sendCommand(byte cmd) {             
  digitalWrite(CS_PIN, LOW);             
  softTransfer(cmd);                     
  digitalWrite(CS_PIN, HIGH);            
}                                        

void writeRegister(byte reg, byte value) { 
  digitalWrite(CS_PIN, LOW);             
  softTransfer(WREG | reg);              
  softTransfer(0x00);                    
  softTransfer(value);                   
  digitalWrite(CS_PIN, HIGH);            
}                                        

byte readRegister(byte reg) {            
  digitalWrite(CS_PIN, LOW);             
  softTransfer(RREG | reg);              
  softTransfer(0x00);                    
  byte val = softTransfer(0x00);         
  digitalWrite(CS_PIN, HIGH);            
  return val;                            
}                                        

void getDeviceID() {                     
  byte id = readRegister(0x00);          
  Serial.print("Device ID: 0b");         
  Serial.println(id, BIN);               
}