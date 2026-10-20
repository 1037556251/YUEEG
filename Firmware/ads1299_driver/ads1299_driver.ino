#include <SPI.h>                       // 引入 Arduino SPI 通信库，用于与 ADS1299 进行 SPI 通信
#include "esp_timer.h"                 // 引入 ESP32 高精度定时器头文件，本代码中未直接使用

// ================== 宏定义区 ==================

/*0x00：Device ID（设备ID，只读）
0x01：CONFIG1（全局配置1）
0x02：CONFIG2（全局配置2）
0x03：CONFIG3（全局配置3）
0x04：LOFF   （导联脱落）
0x05 ~ 0x0C：CH1SET ~ CH8SET（8个通道的配置寄存器）
0x0D：BIAS_SENSP（右腿驱动正端选择）
0x0E：BIAS_SENSN（右腿驱动负端选择）
0x0F：LOFF_SENSP（导联脱落正端选择）
0x10：LOFF_SENSN（导联脱落负端选择）
0x15：MISC1（杂项配置1，用于配置 SRB1）
*/

// ---------- 采样率配置 ----------
#define CONFIG1_REG  0x95              // 定义 CONFIG1 寄存器值：单片模式，500 SPS
#define CONFIG2_REG  0xC0              // 定义 CONFIG2 寄存器值：常规采样，无测试信号
#define CONFIG3_REG  0xEC              // 定义 CONFIG3 寄存器值：内部参考、BIAS 缓冲开启

// ---------- 通道配置 ----------
#define CHnSET_REG   0x60              // 定义通道设置寄存器值：增益 24x，普通电极输入
#define ENABLE_SRB1  0x20              // 定义 MISC1 寄存器值：启用 SRB1
#define BIAS_SENSP   0xFF              // 定义 BIAS 正端选择寄存器值：BIAS 正端全开
#define BIAS_SENSN   0xFF              // 定义 BIAS 负端选择寄存器值：BIAS 负端全开

// ---------- 阻抗测量配置 ----------
#define LOFF_CONFIG   0x06             // 定义 LOFF 寄存器值：选择 6nA，FLEAD_OFF=10(31.2Hz)
#define LOFF_SENSP    0xFF             // 定义 LOFF 正端选择寄存器值：开启所有通道正端注入
#define LOFF_SENSN    0xFF             // 定义 LOFF 负端选择寄存器值：开启所有通道负端注入

// ---------- 模式选择 ----------
#define MODE_CONTINUOUS_READ   1       // 定义连续读取模式编号为 1
#define MODE_IMPEDANCE_MEASURE 2       // 定义阻抗测量模式编号为 2
#define MODE_SELF_TEST         3       // 定义自检模式编号为 3

// ================== 引脚定义 ==================
#define CS_PIN    A3                   // 片选引脚，低电平有效
#define SCLK_PIN  SCK                  // SPI 时钟引脚
#define MOSI_PIN  MOSI                 // SPI 主设备输出从设备输入引脚
#define MISO_PIN  MISO                 // SPI 主设备输入从设备输出引脚
#define DRDY_PIN  A0                   // 数据就绪引脚，低电平表示数据可读
#define START_PIN A2                   // 启动转换引脚
#define RESET_PIN A1                   // 重置引脚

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
volatile bool dataReady = false;       // DRDY 中断标志，volatile 表示该变量可能被中断修改
int currentMode = MODE_CONTINUOUS_READ; // 保存当前工作模式，默认为连续读取模式
double channelDataBuffer[9];           // 存储数据缓冲区：0=STATUS，其余 8 个通道

// ================== 函数声明 ==================
void IRAM_ATTR onDRDYInterrupt();      // 声明 DRDY 中断服务函数，IRAM_ATTR 表示放入 IRAM
void initADS1299();                    // 声明 ADS1299 初始化函数
void startContinuousReadMode();        // 声明启动连续读取模式函数
void startImpedanceMeasurementMode();  // 声明启动阻抗测量模式函数
void startSelfTestMode();              // 声明启动自检模式函数
void readData();                       // 声明读取 ADS1299 数据函数
void convertData(byte *data, double *channelData); // 声明原始数据转换函数
void sendCommand(byte cmd);            // 声明发送单字节命令函数
void writeRegister(byte reg, byte value); // 声明写寄存器函数
byte readRegister(byte reg);           // 声明读寄存器函数，返回一个字节
void getDeviceID();                    // 声明读取设备 ID 函数

// ================== setup ==================
void setup() {                         // Arduino 初始化函数，上电后执行一次
  Serial.begin(115200);                // 初始化串口，波特率 115200

  // 初始化引脚
  pinMode(CS_PIN, OUTPUT);             // 设置片选引脚为输出
  pinMode(SCLK_PIN, OUTPUT);           // 设置 SPI 时钟引脚为输出
  pinMode(MOSI_PIN, OUTPUT);           // 设置 SPI MOSI 引脚为输出
  pinMode(MISO_PIN, INPUT);            // 设置 SPI MISO 引脚为输入
  pinMode(DRDY_PIN, INPUT);            // 设置 DRDY 引脚为输入
  pinMode(START_PIN, OUTPUT);          // 设置 START 引脚为输出
  pinMode(RESET_PIN, OUTPUT);          // 设置 RESET 引脚为输出

  digitalWrite(CS_PIN, LOW);           // 将片选 CS 引脚置低（原注释写“CS 默认拉高”，但代码实际是拉低）
  digitalWrite(START_PIN, LOW);        // 将 START 引脚置低
  digitalWrite(RESET_PIN, HIGH);       // 将 RESET 引脚置高

  delay(100);
  digitalWrite(RESET_PIN, LOW);  // 手动拉低复位
  delay(10);
  digitalWrite(RESET_PIN, HIGH); // 再次拉高唤醒
  delay(500); // 必须等 500ms 让内部基准稳定！
  
  //delay(100);                          // 延时 100ms，等待芯片状态稳定

  // 初始化 SPI
  SPI.begin(SCLK_PIN, MISO_PIN, MOSI_PIN, CS_PIN); // 初始化 SPI 总线，指定时钟、MISO、MOSI、CS 引脚
  SPI.beginTransaction(SPISettings(SPI_CLOCK_DIV8, MSBFIRST, SPI_MODE1)); // 开始 SPI 事务，设置时钟分频/频率、MSB 优先、SPI 模式 1

  // 初始化 ADS1299
  initADS1299();                       // 调用 ADS1299 初始化函数，配置寄存器并启动转换
  getDeviceID();                       // 读取并打印 ADS1299 设备 ID
  Serial.println("ADS1299 初始化完成"); // 打印初始化完成信息

  // 配置外部中断（DRDY 下降沿触发）
  attachInterrupt(digitalPinToInterrupt(DRDY_PIN), onDRDYInterrupt, FALLING); // 将 DRDY 引脚中断绑定到 onDRDYInterrupt，下降沿触发

  currentMode = MODE_CONTINUOUS_READ;  // 设置当前模式为连续读取模式
}                                      // setup 函数结束

// ================== loop ==================
void loop() {                          // Arduino 主循环函数，反复执行
  // 串口命令切换模式
  if (Serial.available()) {            // 检查串口是否有可用数据
    char cmd = Serial.read();          // 从串口读取一个字符
    if (cmd == '1') {                  // 如果收到字符 '1'
      currentMode = MODE_CONTINUOUS_READ; // 设置当前模式为连续读取
      startContinuousReadMode();       // 启动连续读取模式
    } else if (cmd == '2') {           // 如果收到字符 '2'
      currentMode = MODE_IMPEDANCE_MEASURE; // 设置当前模式为阻抗测量
      startImpedanceMeasurementMode(); // 启动阻抗测量模式
    } else if (cmd == '3') {           // 如果收到字符 '3'
      currentMode = MODE_SELF_TEST;    // 设置当前模式为自检
      startSelfTestMode();             // 启动自检模式
    }                                  // 结束模式判断
  }                                    // 结束串口命令处理

  // 有数据时读取
  if (dataReady) {                     // 如果 DRDY 中断置位了数据就绪标志
    dataReady = false;                 // 清除数据就绪标志
    Serial.print("channel:");          // 打印通道数据前缀
    for (int i = 1; i <= 8; i++) {     // 循环输出 8 个通道的数据
      Serial.print(channelDataBuffer[i], 6); // 打印第 i 个通道电压值，保留 6 位小数
      if (i < 8) Serial.print(",");    // 如果不是最后一个通道，打印逗号分隔
    }                                  // 结束 8 通道循环
    Serial.println();                  // 打印换行
  }                                    // 结束数据就绪处理
}                                      // loop 函数结束

// ================== 中断服务函数 ==================


void IRAM_ATTR onDRDYInterrupt() {     // 定义 DRDY 下降沿中断服务函数，IRAM_ATTR 表示放入 IRAM
  readData();                          // 在中断中调用数据读取函数
}                                     // 中断服务函数结束



// ================== 模式配置 ==================
void startContinuousReadMode() {       // 定义启动连续读取模式函数
  sendCommand(RESET);                  // 发送复位命令
  delay(100);                          // 延时 100ms，等待复位完成
  sendCommand(SDATAC);                 // 发送停止连续读取命令，准备写寄存器
  writeRegister(0x01, CONFIG1_REG);    // 写 CONFIG1 寄存器，配置采样率等
  writeRegister(0x02, CONFIG2_REG);    // 写 CONFIG2 寄存器，配置测试信号等
  writeRegister(0x03, CONFIG3_REG);    // 写 CONFIG3 寄存器，配置参考和 BIAS
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); // 循环写通道 1~8 的 CHnSET 寄存器
  writeRegister(0x0D, BIAS_SENSP);     // 写 BIAS 正端选择寄存器
  writeRegister(0x0E, BIAS_SENSN);     // 写 BIAS 负端选择寄存器
  writeRegister(0x15, ENABLE_SRB1);    // 写 MISC1 寄存器，启用 SRB1
  sendCommand(START);                  // 发送启动转换命令
  sendCommand(RDATAC);                 // 发送连续读取数据命令
  Serial.println("1模式已启用");
}                                      // 连续读取模式配置函数结束

void startImpedanceMeasurementMode() { // 定义启动阻抗测量模式函数
  sendCommand(RESET);                  // 发送复位命令
  delay(100);                          // 延时 100ms，等待复位完成
  sendCommand(SDATAC);                 // 发送停止连续读取命令，准备写寄存器
  writeRegister(0x04, LOFF_CONFIG);    // 写 LOFF 寄存器，配置导联脱落/阻抗检测电流和频率
  writeRegister(0x0F, LOFF_SENSP);     // 写 LOFF 正端选择寄存器，开启正端注入
  writeRegister(0x10, LOFF_SENSN);     // 写 LOFF 负端选择寄存器，开启负端注入
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); // 循环写通道 1~8 的 CHnSET 寄存器
  sendCommand(START);                  // 发送启动转换命令
  sendCommand(RDATAC);                 // 发送连续读取数据命令
  Serial.println("阻抗测量模式已启用（注意需解调导联频率信号）"); // 打印阻抗测量模式提示信息
}                                      // 阻抗测量模式配置函数结束

void startSelfTestMode() {             // 定义启动自检模式函数
  sendCommand(RESET);                  // 发送复位命令
  delay(100);                          // 延时 100ms，等待复位完成
  sendCommand(SDATAC);                 // 发送停止连续读取命令，准备写寄存器
  writeRegister(0x01, 0x95);           // 写 CONFIG1 寄存器：500 SPS
  writeRegister(0x02, 0xD1);           // 写 CONFIG2 寄存器：开启测试信号
  writeRegister(0x03, CONFIG3_REG);    // 写 CONFIG3 寄存器：内部参考、BIAS 缓冲开启
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, 0x65); // 循环写通道 1~8 为测试信号输入
  sendCommand(START);                  // 发送启动转换命令
  sendCommand(RDATAC);                 // 发送连续读取数据命令
  Serial.println("自检模式已启用");     // 打印自检模式启用信息
}                                      // 自检模式配置函数结束

// ================== 初始化 ==================
void initADS1299() {                   // 定义 ADS1299 初始化函数
  sendCommand(RESET);                  // 发送复位命令
  delay(100);                          // 延时 100ms，等待复位完成
  sendCommand(SDATAC);                 // 发送停止连续读取命令，准备写寄存器

  writeRegister(0x01, CONFIG1_REG);    // 写 CONFIG1 寄存器，配置采样率等
  writeRegister(0x02, CONFIG2_REG);    // 写 CONFIG2 寄存器，配置测试信号等
  writeRegister(0x03, CONFIG3_REG);    // 写 CONFIG3 寄存器，配置参考和 BIAS
  for (int i = 0x05; i <= 0x0C; i++) writeRegister(i, CHnSET_REG); // 循环写通道 1~8 的 CHnSET 寄存器
  writeRegister(0x0D, BIAS_SENSP);     // 写 BIAS 正端选择寄存器
  writeRegister(0x0E, BIAS_SENSN);     // 写 BIAS 负端选择寄存器
  writeRegister(0x15, ENABLE_SRB1);    // 写 MISC1 寄存器，启用 SRB1

  // 默认关闭导联检测
  writeRegister(0x04, 0x00);           // 写 LOFF 寄存器，关闭导联检测
  writeRegister(0x0F, 0x00);           // 写 LOFF 正端选择寄存器，关闭正端注入
  writeRegister(0x10, 0x00);           // 写 LOFF 负端选择寄存器，关闭负端注入

  sendCommand(START);                  // 发送启动转换命令
  sendCommand(RDATAC);                 // 发送连续读取数据命令
}                                      // ADS1299 初始化函数结束

// ================== 数据读取 ==================
void readData() {                      // 定义读取 ADS1299 数据函数
  byte data[27];                       // 定义 27 字节数组，存放 STATUS 和 8 通道各 3 字节数据
  digitalWrite(CS_PIN, LOW);           // 拉低片选，选中 ADS1299
  for (int i = 0; i < 27; i++) data[i] = SPI.transfer(0x00); // 通过 SPI 连续读取 27 字节数据
  digitalWrite(CS_PIN, HIGH);          // 拉高片选，释放 ADS1299
  convertData(data, channelDataBuffer); // 调用转换函数，将原始数据解析为电压值
  dataReady = true;                    // 设置数据就绪标志，表示数据已经准备好
}                                      // readData 函数结束

void convertData(byte *data, double *channelData) { // 定义原始数据转换函数
  // 解析 STATUS
  long statusValue = ((long)data[0] << 16) | ((long)data[1] << 8) | data[2]; // 将前 3 字节组合成 24 位状态值
  channelData[0] = (double)statusValue; // 将状态值保存到缓冲区第 0 位

  // 转换通道
  for (int i = 0; i < 8; i++) {        // 循环处理 8 个通道
    long raw = ((long)data[3*i+3] << 16) | ((long)data[3*i+4] << 8) | data[3*i+5]; // 组合每个通道的 24 位原始数据
    if (raw & 0x800000) raw |= 0xFF000000; // 如果最高位为 1，进行符号扩展，得到 32 位有符号数
    double vPerLSB = 4.5 / (24.0 * 8388608.0); // 计算每个 LSB 对应的电压值，单位 V
    channelData[i+1] = (double)raw * vPerLSB; // 将原始值转换为电压并保存到对应通道
  }                                      // 结束 8 通道循环
}                                        // convertData 函数结束

// ================== 底层 SPI 操作 ==================
void sendCommand(byte cmd) {             // 定义发送单字节命令函数
  digitalWrite(CS_PIN, LOW);             // 拉低片选，选中 ADS1299
  SPI.transfer(cmd);                     // 通过 SPI 发送命令字节
  digitalWrite(CS_PIN, HIGH);            // 拉高片选，释放 ADS1299
}                                        // sendCommand 函数结束

void writeRegister(byte reg, byte value) { // 定义写寄存器函数
  digitalWrite(CS_PIN, LOW);             // 拉低片选，选中 ADS1299
  SPI.transfer(WREG | reg);              // 发送写寄存器命令和寄存器地址
  SPI.transfer(0x00);                    // 发送写入数量，0x00 表示写 1 个寄存器
  SPI.transfer(value);                   // 发送要写入的寄存器值
  digitalWrite(CS_PIN, HIGH);            // 拉高片选，释放 ADS1299
}                                        // writeRegister 函数结束

byte readRegister(byte reg) {            // 定义读寄存器函数，返回读取值
  digitalWrite(CS_PIN, LOW);             // 拉低片选，选中 ADS1299
  SPI.transfer(RREG | reg);              // 发送读寄存器命令和寄存器地址
  SPI.transfer(0x00);                    // 发送读取数量，0x00 表示读 1 个寄存器
  byte val = SPI.transfer(0x00);         // 通过 SPI 读取寄存器值
  digitalWrite(CS_PIN, HIGH);            // 拉高片选，释放 ADS1299
  return val;                            // 返回读取到的寄存器值
}                                        // readRegister 函数结束

void getDeviceID() {                     // 定义读取设备 ID 函数
  digitalWrite(CS_PIN, LOW);             // 拉低片选，选中 ADS1299
  SPI.transfer(SDATAC);                  // 发送停止连续读取命令
  SPI.transfer(RREG | 0x00);             // 发送读寄存器命令，地址为 0x00，即设备 ID 寄存器
  SPI.transfer(0x00);                    // 发送读取数量，0x00 表示读 1 个寄存器
  byte id = SPI.transfer(0x00);          // 读取设备 ID 字节
  digitalWrite(CS_PIN, HIGH);            // 拉高片选，释放 ADS1299
  Serial.print("Device ID: 0b");         // 打印设备 ID 前缀
  Serial.println(id, BIN);               // 以二进制格式打印设备 ID
}                                        // getDeviceID 函数结束
*/