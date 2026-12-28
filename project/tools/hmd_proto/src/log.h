// 1 行ずつ、コンソールの窓・標準出力・report.txt に書く（落ちてもそこまで残る）
#ifndef LOG_H
#define LOG_H

// report: report.txt のパス。Qt Creator などから起動して窓が無いときは、キー操作のためにコンソールの窓を開く
void logOpen(const wchar_t* report);
void logLine(const char* format, ...);

#endif // LOG_H
