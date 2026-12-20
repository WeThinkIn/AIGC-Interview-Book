# 468. 验证IP地址

中等 · 算法 · [原题](https://leetcode.cn/problems/validate-ip-address/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../467/README.md) · [下一题](../469/README.md)

依据题目给定的两种地址文本格式，对输入字符串分类。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/validate-ip-address/submissions/764051114/) | 83/83 | 0 ms | 100.00% | 19 MB | 92.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按分隔符校验固定格式

点分格式要求四段十进制数字，分别检查长度、字符、前导零和上界。冒号分隔格式要求八段，每段一至四位十六进制字符。

### 为什么成立

分隔后逐段应用定义中的所有约束，段数与每段都满足时才可能拼回合规文本。两套格式的合法字符互斥，因此混用分隔符时不会误判。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

保留空段才能识别多余分隔符。题目只接受完整八段写法。

### Python 3

```python
class Solution:
    def validIPAddress(self, queryIP):
        if "." in queryIP:
            parts = queryIP.split(".")
            if len(parts) == 4 and all(
                1 <= len(x) <= 3
                and x.isascii()
                and x.isdigit()
                and (len(x) == 1 or x[0] != "0")
                and int(x) <= 255
                for x in parts
            ):
                return "IPv4"
        elif ":" in queryIP:
            parts = queryIP.split(":")
            if len(parts) == 8 and all(
                1 <= len(x) <= 4 and all(c in "0123456789abcdefABCDEF" for c in x)
                for x in parts
            ):
                return "IPv6"
        return "Neither"
```

## C++ 与 Java 的实现细节

按分隔符逐段核对，不丢弃末尾的空段。IPv4 额外检查前导零和数值上限，IPv6 限制每段为一到四个十六进制字符。时间 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    string validIPAddress(string queryIP) {
        bool v4 = queryIP.find('.') != string::npos;
        char sep = v4 ? '.' : ':';
        int groups = 0, start = 0, n = queryIP.size(), value = 0;
        for (int i = 0; i <= n; i++) {
            if (i == n || queryIP[i] == sep) {
                int len = i - start;
                if (len == 0 || len > (v4 ? 3 : 4)) return "Neither";
                if (v4 && (value > 255 || (len > 1 && queryIP[start] == '0'))) return "Neither";
                groups++;
                start = i + 1;
                value = 0;
                continue;
            }
            if (i - start >= 4) return "Neither";
            char c = queryIP[i];
            if (c >= '0' && c <= '9')
                value = value * 10 + c - '0';
            else if (v4 || !((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
                return "Neither";
        }
        if (groups != (v4 ? 4 : 8)) return "Neither";
        return v4 ? "IPv4" : "IPv6";
    }
};
```

### Java

```java
class Solution {
    public String validIPAddress(String queryIP) {
        boolean v4 = queryIP.indexOf('.') >= 0;
        char sep = v4 ? '.' : ':';
        int groups = 0, start = 0, n = queryIP.length(), value = 0;
        for (int i = 0; i <= n; i++) {
            if (i == n || queryIP.charAt(i) == sep) {
                int len = i - start;
                if (len == 0 || len > (v4 ? 3 : 4)) return "Neither";
                if (v4 && (value > 255 || (len > 1 && queryIP.charAt(start) == '0')))
                    return "Neither";
                groups++;
                start = i + 1;
                value = 0;
                continue;
            }
            if (i - start >= 4) return "Neither";
            char c = queryIP.charAt(i);
            if (c >= '0' && c <= '9')
                value = value * 10 + c - '0';
            else if (v4 || !((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
                return "Neither";
        }
        if (groups != (v4 ? 4 : 8)) return "Neither";
        return v4 ? "IPv4" : "IPv6";
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
