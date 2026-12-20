# 400. 第 N 位数字

中等 · 算法 · [原题](https://leetcode.cn/problems/nth-digit/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../399/README.md) · [下一题](../401/README.md)

将正整数按顺序拼成数字串，查找指定位置的数字。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/nth-digit/submissions/764047745/) | 72/72 | 0 ms | 100.00% | 19.1 MB | 40.91% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 跳过等位数整数构成的连续区段

先把从一计数的位置换成从零计数的偏移。d 位正整数共有 9×10 的 d−1 次幂个。依次扣除整段的数字长度，剩余偏移除以 d 就能确定具体整数和它内部的位置。

### 为什么成立

等位数区段中每个整数都恰好占 d 个字符，商给出应跳过的整数数量，余数给出从左起的位次。最后用十的幂和整除提取该位。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

题目从一开始计数。第九位是九，第十位是十的十位，第十一位为零，要分清数字串位置和整数内部位次。

### Python 3

```python
class Solution:
    def findNthDigit(self, k):
        if k == 0:
            return 0
        width, base = 1, 1
        k -= 1
        while k >= 9 * width * base:
            k -= 9 * width * base
            base *= 10
            width += 1
        offset, digit = divmod(k, width)
        return (base + offset) // (10 ** (width - 1 - digit)) % 10
```

## C++ 与 Java 的实现细节

按位数跳过整段数字，剩余位置改成从零起算。商给出目标数字，余数给出从左起的数位。用 64 位计算各段长度，时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findNthDigit(int n) {
        long long start = 1, index = (long long)n - 1;
        int digits = 1;
        while (index >= 9 * start * digits) {
            index -= 9 * start * digits;
            start *= 10;
            digits++;
        }
        long long x = start + index / digits;
        for (int i = (int)(index % digits) + 1; i < digits; i++)
            x /= 10;
        return (int)(x % 10);
    }
};
```

### Java

```java
class Solution {
    public int findNthDigit(int n) {
        long start = 1, index = (long) n - 1;
        int digits = 1;
        while (index >= 9 * start * digits) {
            index -= 9 * start * digits;
            start *= 10;
            digits++;
        }
        long x = start + index / digits;
        for (int i = (int) (index % digits) + 1; i < digits; i++)
            x /= 10;
        return (int) (x % 10);
    }
}
```

## 本地复核

Python 3 通过 2 + 81 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
