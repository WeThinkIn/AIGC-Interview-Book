# 504. 七进制数

简单 · 算法 · [原题](https://leetcode.cn/problems/base-7/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../503/README.md) · [下一题](../505/README.md)

将十进制整数输出为七进制字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/base-7/submissions/764052800/) | 241/241 | 0 ms | 100.00% | 18.9 MB | 96.36% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 反复除七取余

处理绝对值，每次取出最低位并将商作为下一轮输入。最后一起翻转所有数位和可选负号。

### 为什么成立

每一步都满足原数等于商乘七加余数，所以余数依次给出从低到高的七进制位。

时间复杂度为 `O(log(|num|+2))`，辅助空间为 `O(log(|num|+2))`。

### 边界条件

零不会进入循环，须单独返回。处理绝对值也避免负数整除向下取整的问题。

### Python 3

```python
class Solution:
    def convertToBase7(self, num):
        if not num:
            return "0"
        x = abs(num)
        out = []
        while x:
            x, digit = divmod(x, 7)
            out.append(str(digit))
        if num < 0:
            out.append("-")
        return "".join(reversed(out))
```

## C++ 与 Java 的实现细节

反复除以七，余数依次给出从低位到高位的数字。单独处理负号，零也需要一位。时间与输出位数成正比，额外存储由结果缓冲区决定。

### C++

```cpp
class Solution {
public:
    string convertToBase7(int num) {
        int x = abs(num);
        string ans;
        do {
            ans += char('0' + x % 7);
            x /= 7;
        } while (x);
        if (num < 0) ans += '-';
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
```

### Java

```java
class Solution {
    public String convertToBase7(int num) {
        return Integer.toString(num, 7);
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
