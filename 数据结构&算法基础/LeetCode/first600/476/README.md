# 476. 数字的补数

简单 · 算法 · [原题](https://leetcode.cn/problems/number-complement/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../475/README.md) · [下一题](../477/README.md)

翻转正整数二进制表示的全部有效位，返回所得数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/number-complement/submissions/764051472/) | 154/154 | 1 ms | 5.99% | 19.1 MB | 39.63% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/number-complement/submissions/764147228/) | 154/154 | 0 ms | 100.00% | 19.1 MB | 43.38% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用有效位宽构造全一掩码

先得到有效位数 w，将一左移 w 位再减一生成 w 个低位均为一的掩码，最后与原数异或。

### 为什么成立

有效范围内与一异或会反转该位，范围外与零异或保持为零，恰好只取有效位的补数。

时间复杂度为 `O(1)，按题设定宽整数计`，辅助空间为 `O(1)`。

### 边界条件

输入保证为正。直接对 Python 整数按位取反会引入无限符号扩展。

### Python 3 · 基础解

```python
class Solution:
    def findComplement(self, num):
        return ((1 << num.bit_length()) - 1) ^ num
```

## 从同位宽的全一整数中做减法

由最高位的位置确定有效宽度，构造该宽度内的最大整数，再减去原值。

被减数中每个有效位都是 1。逐位减去原值时不会借位，差恰好在每个有效位取反。

时间为 O(1)，固定字长，辅助空间为 O(1)。二的整数次幂会变成低位全部为 1 的数。若原数的每一位都是 1，答案为零。

### Python 3 · 对照解

```python
class Solution:
    def findComplement(self, num):
        return (1 << num.bit_length()) - 1 - num
```

## C++ 与 Java 的实现细节

先把最高有效位以下的位都扩成一，得到只覆盖有效位的掩码。原数和掩码异或可避免翻转前导零。32 位运算下时间、空间都是 O(1)。

### C++

```cpp
class Solution {
public:
    int findComplement(int num) {
        int mask = num;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        return mask ^ num;
    }
};
```

### Java

```java
class Solution {
    public int findComplement(int num) {
        int mask = num;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        return mask ^ num;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
