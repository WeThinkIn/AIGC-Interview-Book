# 65. 有效数字

困难 · 算法 · [原题](https://leetcode.cn/problems/valid-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../64/README.md) · [下一题](../66/README.md)

按给定语法识别可选正负号、小数部分和科学计数法指数。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/valid-number/submissions/764035125/) | 1501/1501 | 1 ms | 51.94% | 19.1 MB | 50.53% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/valid-number/submissions/764041233/) | 1501/1501 | 1 ms | 51.94% | 18.9 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 指数出现后重新要求至少一位数字

保存当前部分是否读到数字、是否已有点号以及是否进入指数段。正负号只能在开头或指数标记后出现。读到指数标记时，先验证前半部分，再清空数字标记。

### 为什么成立

尾数至少含一位数字且至多一个小数点。指数只能出现一次且其后必须是整数。各个条件都在扫描当下或字符串结束时检查，因此接受的字符串正好满足语法。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

4. 与 −.9 都合法，孤立的小数点、1e+ 和 2e3.5 都应拒绝。

### Python 3 · 基础解

```python
class Solution:
    def isNumber(self, s: str) -> bool:
        digit = dot = exponent = False
        for i, ch in enumerate(s):
            if "0" <= ch <= "9":
                digit = True
            elif ch in "+-":
                if i and s[i - 1] not in "eE":
                    return False
            elif ch == ".":
                if exponent or dot:
                    return False
                dot = True
            elif ch in "eE":
                if exponent or not digit:
                    return False
                exponent = True
                digit = False
            else:
                return False
        return digit
```

## 按十进制语法整串匹配

把有效数字拆成可选符号、尾数和可选指数。尾数分成有整数部分与省略整数部分两支，后者的小数部分至少有一位。

两支用首字符是数字还是小数点来区分。若有指数，符号后必须跟一到多位数字。整串匹配要求全部字符都能由这些规则解释。

时间为 O(n)，辅助空间为 O(1)。允许 4. 和 .9，单独的小数点、空指数和带小数的指数都不允许。

### Python 3 · 对照解

```python
import re


class Solution:
    def isNumber(self, s):
        return (
            re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s
            )
            is not None
        )
```

## C++ 与 Java 的实现细节

维护是否已有数字、是否进入指数以及是否出现小数点。指数开始时重置数字标记，保证指数部分至少有一位整数。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isNumber(string s) {
        bool digit = false, exp = false, dot = false;
        for (int i = 0; i < s.size(); i++) {
            char c = s[i];
            if (c >= '0' && c <= '9')
                digit = true;
            else if (c == '+' || c == '-') {
                if (i != 0 && s[i - 1] != 'e' && s[i - 1] != 'E') return false;
            } else if (c == '.') {
                if (dot || exp) return false;
                dot = true;
            } else if (c == 'e' || c == 'E') {
                if (exp || !digit) return false;
                exp = true;
                digit = false;
            } else
                return false;
        }
        return digit;
    }
};
```

### Java

```java
class Solution {
    public boolean isNumber(String s) {
        boolean digit = false, exp = false, dot = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9')
                digit = true;
            else if (c == '+' || c == '-') {
                if (i != 0 && s.charAt(i - 1) != 'e' && s.charAt(i - 1) != 'E')
                    return false;
            } else if (c == '.') {
                if (dot || exp)
                    return false;
                dot = true;
            } else if (c == 'e' || c == 'E') {
                if (exp || !digit)
                    return false;
                exp = true;
                digit = false;
            } else
                return false;
        }
        return digit;
    }
}
```

## 本地复核

基础解 通过 3 + 4680 组、对照解 通过 3 + 4680 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
