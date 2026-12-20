# 405. 数字转换为十六进制数

简单 · 算法 · [原题](https://leetcode.cn/problems/convert-a-number-to-hexadecimal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../404/README.md) · [下一题](../406/README.md)

把三十二位整数写成没有多余前导零的小写十六进制串，负数按补码表示。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/convert-a-number-to-hexadecimal/submissions/764048057/) | 100/100 | 0 ms | 100.00% | 19.2 MB | 20.50% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按四位一组读取三十二位补码

先截取低三十二位，再用掩码取得最低四位，查表得到对应字符。右移四位后重复，最后反转字符次序。

### 为什么成立

十六进制每位正好表示四个二进制位。每次取得的是当前最低位，右移相当于删除这一位。

时间复杂度为 `O(1)，至多八个十六进制位`，辅助空间为 `O(1)`。

### 边界条件

负数须先限制字长，否则 Python 算术右移会不断补一。零需要单独输出。

### Python 3

```python
class Solution:
    def toHex(self, num):
        if num == 0:
            return "0"
        num &= 0xFFFFFFFF
        digits = "0123456789abcdef"
        seq = []
        while num:
            seq.append(digits[num & 15])
            num >>= 4
        return "".join(reversed(seq))
```

## C++ 与 Java 的实现细节

一次提取低四位并逻辑右移，负数按 32 位补码处理。零也至少执行一次。最多生成八个十六进制字符，时间和空间是常数。

### C++

```cpp
class Solution {
public:
    string toHex(int num) {
        unsigned x = num;
        string out;
        do {
            out += "0123456789abcdef"[x & 15];
            x >>= 4;
        } while (x);
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public String toHex(int num) {
        char[] out = new char[8];
        int i = 8;
        do {
            out[--i] = "0123456789abcdef".charAt(num & 15);
            num >>>= 4;
        } while (num != 0);
        return new String(out, i, 8 - i);
    }
}
```

## 本地复核

Python 3 通过 2 + 70 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
