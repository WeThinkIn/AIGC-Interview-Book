# 67. 二进制求和

中等 · 算法 · [原题](https://leetcode.cn/problems/add-binary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../66/README.md) · [下一题](../68/README.md)

求两个非负二进制字符串的和，结果也用二进制表示。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/add-binary/submissions/764035216/) | 296/296 | 0 ms | 100.00% | 19.2 MB | 26.64% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 利用二进制与整数块的直接转换

把两个二进制串按基数 2 解析为 Python 整数，求和后按 b 格式输出。二进制与整数内部的二进制块可以直接对应。

### 为什么成立

第 i 个低位的权值为 2ⁱ。解析、整数加法和重新编码保持该权值定义，因此输出就是二进制和。CPython 的二进制转换不经过十进制字符串。

时间复杂度为 `O(m+n) 位操作量级`，辅助空间为 `O(m+n) 位`。

### 边界条件

整数并非固定宽度，不能把空间写成常数。如果面试禁止整体转换，可从最低位逐位相加并维护一位进位。

### Python 3

```python
class Solution:
    def addBinary(self, a: str, b: str) -> str:
        return format(int(a, 2) + int(b, 2), "b")
```

## C++ 与 Java 的实现细节

沿两个字符串从右向左累加，低位作为当前输出，高位作为进位，最终一次翻转。时间 O(m+n)，结果缓冲占 O(max(m,n))。

### C++

```cpp
class Solution {
public:
    string addBinary(string a, string b) {
        int i = int(a.size()) - 1, j = int(b.size()) - 1, carry = 0;
        string out;
        while (i >= 0 || j >= 0 || carry) {
            if (i >= 0) carry += a[i--] - '0';
            if (j >= 0) carry += b[j--] - '0';
            out += char('0' + (carry & 1));
            carry >>= 1;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public String addBinary(String a, String b) {
        StringBuilder out = new StringBuilder();
        int i = a.length() - 1, j = b.length() - 1, carry = 0;
        while (i >= 0 || j >= 0 || carry != 0) {
            if (i >= 0)
                carry += a.charAt(i--) - '0';
            if (j >= 0)
                carry += b.charAt(j--) - '0';
            out.append((char) ('0' + (carry & 1)));
            carry >>= 1;
        }
        return out.reverse().toString();
    }
}
```

## 本地复核

Python 3 通过 2 + 101 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
