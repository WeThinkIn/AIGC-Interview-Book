# 66. 加一

简单 · 算法 · [原题](https://leetcode.cn/problems/plus-one/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../65/README.md) · [下一题](../67/README.md)

用十进制数字数组表示一个整数，求它加 1 后的数组。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/plus-one/submissions/764035171/) | 115/115 | 0 ms | 100.00% | 19.1 MB | 44.12% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只处理末尾连续的 9

从末位开始。遇到 9 就置零并继续进位，遇到小于 9 的数字就将它加一并立即返回。

### 为什么成立

加一时低位向高位传播的进位只能是 1。第一个非 9 数位会吸收该进位，因此更高位保持原状。

时间复杂度为 `最坏 O(n)`，辅助空间为 `O(1)，不含返回值`。

### 边界条件

所有数位都为 9 时需要补一个最高位 1。本实现会修改传入的数字数组。

### Python 3

```python
class Solution:
    def plusOne(self, digits: list[int]) -> list[int]:
        for i in range(len(digits) - 1, -1, -1):
            if digits[i] < 9:
                digits[i] += 1
                return digits
            digits[i] = 0
        return [1] + digits
```

## C++ 与 Java 的实现细节

从末位向前清零连续的九，首次遇到小于九的位时加一并结束。全九时需要额外的最高位。最坏时间 O(n)，不计扩展后的结果空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> plusOne(vector<int>& digits) {
        for (int i = int(digits.size()) - 1; i >= 0; i--) {
            if (digits[i] != 9) {
                digits[i]++;
                return digits;
            }
            digits[i] = 0;
        }
        digits.insert(digits.begin(), 1);
        return digits;
    }
};
```

### Java

```java
class Solution {
    public int[] plusOne(int[] digits) {
        for (int i = digits.length - 1; i >= 0; i--) {
            if (digits[i] != 9) {
                digits[i]++;
                return digits;
            }
            digits[i] = 0;
        }
        int[] a = new int[digits.length + 1];
        a[0] = 1;
        return a;
    }
}
```

## 本地复核

Python 3 通过 4 + 100 组、C++ 通过 4 + 9 组、Java 通过 4 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
