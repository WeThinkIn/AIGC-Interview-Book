# 13. 罗马数字转整数

简单 · 算法 · [原题](https://leetcode.cn/problems/roman-to-integer/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../12/README.md) · [下一题](../14/README.md)

把一个合法的罗马数字还原为十进制整数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/roman-to-integer/submissions/764033294/) | 3999/3999 | 4 ms | 72.21% | 19.2 MB | 14.07% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逆向扫描识别减法对

从右往左读，保存右侧紧邻符号的数值。当前值小于它时做减法，其余情况做加法。

### 为什么成立

在合法表示中，只有减法组合的第一项比右邻居小。给每个符号确定一次正负号再求和，恰好得到原数。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

输入保证合法。若要检查任意字符串是否遵循罗马数字规则，还需检查连续重复和允许的减法组合。

### Python 3

```python
class Solution:
    def romanToInt(self, s: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total = previous = 0
        for symbol in reversed(s):
            value = values[symbol]
            total += -value if value < previous else value
            previous = value
        return total
```

## C++ 与 Java 的实现细节

从右到左解读。若当前面额小于紧邻的右侧面额，它属于减法记号，应当扣除。输入合法时一次扫描即可，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
    int value(char c) {
        switch (c) {
            case 'I':
                return 1;
            case 'V':
                return 5;
            case 'X':
                return 10;
            case 'L':
                return 50;
            case 'C':
                return 100;
            case 'D':
                return 500;
            default:
                return 1000;
        }
    }

public:
    int romanToInt(string s) {
        int last = 0, total = 0;
        for (int i = int(s.size()) - 1; i >= 0; i--) {
            int x = value(s[i]);
            total += x < last ? -x : x;
            last = x;
        }
        return total;
    }
};
```

### Java

```java
class Solution {
    int value(char c) {
        switch (c) {
            case 'I':
                return 1;
            case 'V':
                return 5;
            case 'X':
                return 10;
            case 'L':
                return 50;
            case 'C':
                return 100;
            case 'D':
                return 500;
            default:
                return 1000;
        }
    }
    public int romanToInt(String s) {
        int last = 0, total = 0;
        for (int i = s.length() - 1; i >= 0; i--) {
            int x = value(s.charAt(i));
            total += x < last ? -x : x;
            last = x;
        }
        return total;
    }
}
```

## 本地复核

Python 3 通过 3 + 3999 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
