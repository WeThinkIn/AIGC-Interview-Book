# 258. 各位相加

简单 · 算法 · [原题](https://leetcode.cn/problems/add-digits/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../257/README.md) · [下一题](../259/README.md)

反复把十进制各位求和直到只剩一位，返回最终结果。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/add-digits/submissions/764043235/) | 1101/1101 | 0 ms | 100.00% | 19.1 MB | 44.10% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用模九同余求数根

正整数直接映射到 1 至 9 中与原数模九同余的那个值，零单独处理。

### 为什么成立

十的每个非负整数次幂模九都余一，按位求和保持模九余数。正整数的位和仍为正，终止时只能落在 1 至 9 中。

时间复杂度为 `O(1)`，辅助空间为 `O(1)`。

### 边界条件

正的九的倍数最终得到 9，不能直接返回模九余数。

### Python 3

```python
class Solution:
    def addDigits(self, num):
        return 0 if num == 0 else 1 + (num - 1) % 9
```

## C++ 与 Java 的实现细节

十进制位权模 9 均为 1，反复求和保持余数。正数的数根落在 1 到 9，原数为零时单独返回。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int addDigits(int num) {
        return num == 0 ? 0 : 1 + (num - 1) % 9;
    }
};
```

### Java

```java
class Solution {
    public int addDigits(int num) {
        return num == 0 ? 0 : 1 + (num - 1) % 9;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
