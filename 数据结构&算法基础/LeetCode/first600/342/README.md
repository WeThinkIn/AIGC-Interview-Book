# 342. 4的幂

简单 · 算法 · [原题](https://leetcode.cn/problems/power-of-four/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../341/README.md) · [下一题](../343/README.md)

判断给定整数是否为 4 的非负整数次幂。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/power-of-four/submissions/764045282/) | 1063/1063 | 0 ms | 100.00% | 19 MB | 84.29% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 结合单置位与模三余数

先验证 n 是 2 的幂，再检查模三余数是否为一。

### 为什么成立

2 模三等于负一，所以 2 的幂在指数为偶数时模三余一，在奇数时余二。偶数次的二次幂恰好可以写成四的幂。

时间复杂度为 `O(1)，按题设定宽整数计`，辅助空间为 `O(1)`。

### 边界条件

必须先判定只有一位为 1。单独检查余数会接受 7 等不合法值。

### Python 3

```python
class Solution:
    def isPowerOfFour(self, n):
        return n > 0 and (n & (n - 1)) == 0 and n % 3 == 1
```

## C++ 与 Java 的实现细节

先检查是否只有一个置位，再检查该位是否处于从零计数的偶数位置。掩码覆盖 32 位整数的所有偶数位。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    bool isPowerOfFour(int n) {
        return n > 0 && (n & (n - 1)) == 0 && (n & 0x55555555) != 0;
    }
};
```

### Java

```java
class Solution {
    public boolean isPowerOfFour(int n) {
        return n > 0 && (n & (n - 1)) == 0 && (n & 0x55555555) != 0;
    }
}
```

## 本地复核

Python 3 通过 3 + 91 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
