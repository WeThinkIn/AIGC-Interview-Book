# 326. 3 的幂

简单 · 算法 · [原题](https://leetcode.cn/problems/power-of-three/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../325/README.md) · [下一题](../327/README.md)

判断整数是否是 3 的非负整数次幂。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/power-of-three/submissions/764044631/) | 21040/21040 | 5 ms | 79.86% | 19 MB | 81.12% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 判断输入是否整除 3¹⁹

有符号三十二位范围内最大的三的幂是 3¹⁹，即 1162261467。检查 n 是否为它的正因子。

### 为什么成立

3 是质数，3¹⁹ 的任意正因子都只能是 3 的某个非负整数次幂。反过来，题设范围内的三的幂都整除它。

时间复杂度为 `O(1)，按 32 位整数计`，辅助空间为 `O(1)`。

### 边界条件

先检查正数以免对零取模。若输入范围改变，需要重新计算最大幂。

### Python 3

```python
class Solution:
    def isPowerOfThree(self, n):
        return n > 0 and 1162261467 % n == 0
```

## C++ 与 Java 的实现细节

32 位有符号整数内最大的 3 的幂是 3 的 19 次方。它的正因子只含质因子 3，因此可以直接做整除判断。时间与空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    bool isPowerOfThree(int n) {
        return n > 0 && 1162261467 % n == 0;
    }
};
```

### Java

```java
class Solution {
    public boolean isPowerOfThree(int n) {
        return n > 0 && 1162261467 % n == 0;
    }
}
```

## 本地复核

Python 3 通过 3 + 95 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
