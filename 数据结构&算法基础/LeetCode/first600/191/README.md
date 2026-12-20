# 191. 位1的个数

简单 · 算法 · [原题](https://leetcode.cn/problems/number-of-1-bits/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../190/README.md) · [下一题](../192/README.md)

统计给定正整数的二进制表示中一的个数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/number-of-1-bits/submissions/764039481/) | 598/598 | 0 ms | 100.00% | 19 MB | 87.68% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用整数置位计数读取二进制中的一

调用整数的 bit_count 方法，直接统计其二进制中置为一的位数。

### 为什么成立

无符号整数的各位与其二进制表示逐位对应，前导零既不改变值，也不影响置位数。

时间复杂度为 `固定 32 位下 O(1)`，辅助空间为 `O(1)`。

### 边界条件

输入是整数。若不依赖内建位计数，也可反复清除最低位的一，直到数值为零。

### Python 3

```python
class Solution:
    def hammingWeight(self, n):
        return n.bit_count()
```

## C++ 与 Java 的实现细节

按完整 32 位表示统计置位数。C++ 使用编译器提供的 popcount，Java 使用 Integer.bitCount。固定位宽下时间和空间均为常数。

### C++

```cpp
class Solution {
public:
    int hammingWeight(int n) { return __builtin_popcount(static_cast<unsigned>(n)); }
};
```

### Java

```java
class Solution {
    public int hammingWeight(int n) {
        return Integer.bitCount(n);
    }
}
```

## 本地复核

Python 3 通过 3 + 70 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
