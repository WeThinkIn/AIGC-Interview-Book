# 367. 有效的完全平方数

简单 · 算法 · [原题](https://leetcode.cn/problems/valid-perfect-square/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../366/README.md) · [下一题](../368/README.md)

不调用开方库函数，判断正整数是否为完全平方数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/valid-perfect-square/submissions/764045986/) | 72/72 | 0 ms | 100.00% | 19.2 MB | 18.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 牛顿迭代求整数平方根

从输入本身开始，若平方偏大，就用当前值和目标除以当前值的平均数向下取整作为新估计。

### 为什么成立

只要估计的平方大于目标，下一次估计就会严格减小。算术平均数不小于几何平均数，取整后也不会低于目标平方根的下取整，所以最终停在该整数。

时间复杂度为 `O(log num)，按定宽整数运算计`，辅助空间为 `O(1)`。

### 边界条件

输入保证为正。用平方相等确认完全平方数，避免浮点误差。

### Python 3

```python
class Solution:
    def isPerfectSquare(self, num):
        x = num
        while x * x > num:
            x = (x + num // x) // 2
        return x * x == num
```

## C++ 与 Java 的实现细节

从原数开始作整数牛顿迭代，估计值大于平方根时不断下降。平方比较使用 64 位，避免 32 位中间乘积溢出。时间上界 O(log num)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isPerfectSquare(int num) {
        long long x = num;
        while (x * x > num)
            x = (x + num / x) / 2;
        return x * x == num;
    }
};
```

### Java

```java
class Solution {
    public boolean isPerfectSquare(int num) {
        long x = num;
        while (x * x > num)
            x = (x + num / x) / 2;
        return x * x == num;
    }
}
```

## 本地复核

Python 3 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
