# 359. 日志速率限制器

简单 · 算法 · [原题](https://leetcode.cn/problems/logger-rate-limiter/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../358/README.md) · [下一题](../360/README.md)

按非递减时间接收消息，判断同一消息距上一次输出是否至少十秒。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0359.Logger%20Rate%20Limiter/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按消息保存下一次允许输出的时刻

每条消息只保存一个时间阈值。达到阈值才允许打印，并把它的下次可用时刻更新为当前时间加十。

### 为什么成立

两次真正输出之间至少相隔十秒的条件恰好由下次允许时刻表示。被拒绝的消息不会改变上次输出时间。

时间复杂度为 `每次期望 O(1)`，辅助空间为 `O(u)，u 为不同消息数`。

### 边界条件

恰好相隔十秒可以输出，不同消息的计时互不影响。

### Python 3

```python
class Logger:
    def __init__(self):
        self.allowed = {}

    def shouldPrintMessage(self, timestamp, message):
        if timestamp < self.allowed.get(message, 0):
            return False
        self.allowed[message] = timestamp + 10
        return True
```

## C++ 与 Java 的实现细节

时间戳按非递减顺序到来，只记录每条消息最近一次成功输出的时间。被拦下的重复消息不刷新计时器。按消息长度有界计，单次期望 O(1)，空间 O(不同消息数)。

### C++

```cpp
class Logger {
    unordered_map<string, int> last;

public:
    bool shouldPrintMessage(int timestamp, string message) {
        auto p = last.find(message);
        if (p != last.end() && timestamp - p->second < 10) return false;
        last[message] = timestamp;
        return true;
    }
};
```

### Java

```java
class Logger {
    private final Map<String, Integer> last = new HashMap<>();
    public boolean shouldPrintMessage(int timestamp, String message) {
        Integer t = last.get(message);
        if (t != null && timestamp - t < 10) return false;
        last.put(message, timestamp);
        return true;
    }
}
```

## 本地复核

Python 3 通过 1 项断言、C++ 通过 0 + 1 组、Java 通过 0 + 1 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
