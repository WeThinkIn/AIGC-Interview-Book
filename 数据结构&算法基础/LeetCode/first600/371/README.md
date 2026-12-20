# 371. 两整数之和

中等 · 算法 · [原题](https://leetcode.cn/problems/sum-of-two-integers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../370/README.md) · [下一题](../372/README.md)

不用加减运算符，求两个有符号整数的和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sum-of-two-integers/submissions/764046086/) | 31/31 | 0 ms | 100.00% | 19.2 MB | 14.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 异或求无进位和，按位与提取进位

异或得到各位相加但不进位的结果，按位与再左移得到待加的进位。每轮都截断到三十二位，直至进位为零。

### 为什么成立

每个二进制位的真实和都等于异或位加上进位贡献。该分解保持模 2³² 的和不变，进位的最低有效位置每轮至少左移一位。

时间复杂度为 `O(w)，w 为整数位宽`，辅助空间为 `O(1)，按 32 位计`。

### 边界条件

Python 整数没有固定位宽。先用掩码限制宽度，最后按符号位将补码还原为有符号数。

### Python 3

```python
class Solution:
    def getSum(self, a, b):
        mask = 0xFFFFFFFF
        a &= mask
        b &= mask
        while b:
            a, b = (a ^ b) & mask, ((a & b) << 1) & mask
        return a if a <= 0x7FFFFFFF else ~(a ^ mask)
```

## C++ 与 Java 的实现细节

异或计算无进位和，按位与左移得到进位。只要仍有进位就继续合并。C++ 使用无符号左移，Java 按 32 位补码运算。最多迭代 32 轮，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int getSum(int a, int b) {
        unsigned x = a, y = b;
        while (y) {
            unsigned carry = (x & y) << 1;
            x ^= y;
            y = carry;
        }
        return (int)x;
    }
};
```

### Java

```java
class Solution {
    public int getSum(int a, int b) {
        while (b != 0) {
            int carry = (a & b) << 1;
            a ^= b;
            b = carry;
        }
        return a;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
