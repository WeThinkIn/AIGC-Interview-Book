# 415. 字符串相加

简单 · 算法 · [原题](https://leetcode.cn/problems/add-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../414/README.md) · [下一题](../416/README.md)

不用大整数转换，把两个非负整数的十进制字符串相加。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/add-strings/submissions/764048591/) | 317/317 | 4 ms | 76.81% | 19.2 MB | 65.34% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从个位向左模拟十进制加法

从两串末尾同时向前扫描，把本位两个数字与低位进位相加，除以十的商留给下一位，余数写入结果。

### 为什么成立

任一位的总贡献可唯一拆成一个本位数字与一个高位进位。已输出的低位无需再改动，递推到所有数字和进位都耗尽即可。

时间复杂度为 `O(m+n)`，辅助空间为 `O(max(m,n))`。

### 边界条件

两串长度不同，短串用尽后只累加长串。最高位还可能产生一次进位。

### Python 3

```python
class Solution:
    def addStrings(self, num1, num2):
        i, j = len(num1) - 1, len(num2) - 1
        carry = 0
        digits = []
        while i >= 0 or j >= 0 or carry:
            if i >= 0:
                carry += ord(num1[i]) - 48
                i -= 1
            if j >= 0:
                carry += ord(num2[j]) - 48
                j -= 1
            carry, d = divmod(carry, 10)
            digits.append(chr(48 + d))
        return "".join(reversed(digits))
```

## C++ 与 Java 的实现细节

两串从末位同时向前走。当前位由两位数字加进位后模十得到，除十得到下一位进位。只在最后翻转一次。时间和存储均为 O(max(m,n))，无需大整数库。

### C++

```cpp
class Solution {
public:
    string addStrings(string num1, string num2) {
        int i = num1.size(), j = num2.size(), carry = 0;
        string out;
        while (i || j || carry) {
            if (i) carry += num1[--i] - '0';
            if (j) carry += num2[--j] - '0';
            out += char('0' + carry % 10);
            carry /= 10;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public String addStrings(String num1, String num2) {
        int i = num1.length(), j = num2.length(), carry = 0;
        StringBuilder out = new StringBuilder();
        while (i > 0 || j > 0 || carry > 0) {
            if (i > 0) carry += num1.charAt(--i) - '0';
            if (j > 0) carry += num2.charAt(--j) - '0';
            out.append((char) ('0' + carry % 10));
            carry /= 10;
        }
        return out.reverse().toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
