# 231. 2 的幂

简单 · 算法 · [原题](https://leetcode.cn/problems/power-of-two/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../230/README.md) · [下一题](../232/README.md)

判断一个整数是否等于 2 的某个非负整数次幂。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/power-of-two/submissions/764043072/) | 1110/1110 | 1 ms | 20.85% | 19.1 MB | 37.49% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/power-of-two/submissions/764145368/) | 1110/1110 | 0 ms | 100.00% | 19.1 MB | 46.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 消去最低的一位 1

若整数为正，用它和减一后的值做按位与，检查是否得到零。

### 为什么成立

减一会将最低的一位 1 变成零并翻转其低位。按位与只消去该位，因此结果为零说明原数恰有一个二进制位为 1。

时间复杂度为 `O(1)，按题设定宽整数计`，辅助空间为 `O(1)`。

### 边界条件

零也会得到零，必须先排除非正数。1 对应零次幂。

### Python 3 · 基础解

```python
class Solution:
    def isPowerOfTwo(self, n):
        return n > 0 and n & (n - 1) == 0
```

## 以最大合法二次幂检验正约数

先排除非正数，再检验它能否整除 2 的 30 次方。

2 的 30 次方是值域内最大的合法数。它的正约数恰为从 2 的零次方到 30 次方的各个幂。

时间为 O(1)，辅助空间为 O(1)。短路判断排除零。这个常量与题目位宽有关，主版的位运算能推广到更大的正整数。

### Python 3 · 对照解

```python
class Solution:
    def isPowerOfTwo(self, n):
        return n > 0 and (1 << 30) % n == 0
```

## C++ 与 Java 的实现细节

正数中只有二的幂恰好有一个置位。清除最低置位后应为零，先排除非正数也能避免最小整数减一。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    bool isPowerOfTwo(int n) {
        return n > 0 && (n & (n - 1)) == 0;
    }
};
```

### Java

```java
class Solution {
    public boolean isPowerOfTwo(int n) {
        return n > 0 && (n & (n - 1)) == 0;
    }
}
```

## 本地复核

基础解 通过 3 + 193 组、对照解 通过 3 + 193 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
