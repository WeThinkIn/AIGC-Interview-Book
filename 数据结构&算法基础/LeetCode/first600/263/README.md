# 263. 丑数

简单 · 算法 · [原题](https://leetcode.cn/problems/ugly-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../262/README.md) · [下一题](../264/README.md)

判断一个正整数的质因子是否只可能是 2、3、5。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/ugly-number/submissions/764043344/) | 1013/1013 | 2 ms | 16.59% | 19 MB | 79.27% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/ugly-number/submissions/764145539/) | 1013/1013 | 0 ms | 100.00% | 19.1 MB | 50.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 依次除尽三个允许的质因子

对三种允许的质因子逐个连续整除，最终检查余下的值是否为一。

### 为什么成立

唯一分解定理保证每种质因子的幂次确定。移去允许的全部因子后，若仍大于一，就至少含有一个其他质因子。

时间复杂度为 `O(log(n+1))，n 为正时`，辅助空间为 `O(1)`。

### 边界条件

先排除非正数，尤其是零，否则反复整除不会结束。1 本身符合条件。

### Python 3 · 基础解

```python
class Solution:
    def isUgly(self, n):
        if n <= 0:
            return False
        for p in (2, 3, 5):
            while n % p == 0:
                n //= p
        return n == 1
```

## 用足够大的质因数幂检验整除

对正整数判断它是否整除 30 的 30 次方，直接利用题目给出的整数上界。

任一合法数的每种质因数指数最多为 30，否则至少达到 2 的 31 次方。30 的 30 次方恰好包含各 30 个因子 2、3、5，正约数也不可能包含其他素因子。

时间为 给定 32 位值域下 O(1)，辅助空间为 O(1)。Python 可以精确存放这个常量。固定宽度整数语言要避免溢出，值域变化时需重新推导指数。

### Python 3 · 对照解

```python
class Solution:
    def isUgly(self, n):
        return n > 0 and (30**30) % n == 0
```

## C++ 与 Java 的实现细节

排除非正数后，反复除去 2、3、5。最后余数等于 1 表示没有其他质因子。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isUgly(int n) {
        if (n <= 0) return false;
        for (int p : {2, 3, 5})
            while (n % p == 0)
                n /= p;
        return n == 1;
    }
};
```

### Java

```java
class Solution {
    public boolean isUgly(int n) {
        if (n <= 0) return false;
        for (int p : new int[] {2, 3, 5})
            while (n % p == 0)
                n /= p;
        return n == 1;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
