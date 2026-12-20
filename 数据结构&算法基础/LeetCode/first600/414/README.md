# 414. 第三大的数

简单 · 算法 · [原题](https://leetcode.cn/problems/third-maximum-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../413/README.md) · [下一题](../415/README.md)

返回第三大的不同整数，不足三种时返回最大值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/third-maximum-number/submissions/764048536/) | 35/35 | 0 ms | 100.00% | 19.4 MB | 95.69% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 维护三个不同的最大值

用三个递减变量保存目前最大的三个不同数。忽略重复项，再根据插入位置依次后移较小值。

### 为什么成立

新数只可能替换前三名中的某个位置或不入选。原本前三之外的值不会因加入新数而上升，因此只存三项已足够。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

用负无穷初始化，避免和最小整数冲突。重复的最大值只算一名。

### Python 3

```python
class Solution:
    def thirdMax(self, nums):
        a = b = c = float("-inf")
        for x in nums:
            if x == a or x == b or x == c:
                continue
            if x > a:
                a, b, c = x, a, b
            elif x > b:
                b, c = x, b
            elif x > c:
                c = x
        return c if c != float("-inf") else a
```

## C++ 与 Java 的实现细节

只维护三个严格递减的候选值，重复数直接跳过。以比最小 int 更小的 64 位数为哨兵，避免漏掉合法的最小整数。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int thirdMax(vector<int>& nums) {
        long long empty = (long long)INT_MIN - 1, a = empty, b = empty, c = empty;
        for (int x : nums) {
            if (x == a || x == b || x == c) continue;
            if (x > a) {
                c = b;
                b = a;
                a = x;
            } else if (x > b) {
                c = b;
                b = x;
            } else if (x > c)
                c = x;
        }
        return (int)(c == empty ? a : c);
    }
};
```

### Java

```java
class Solution {
    public int thirdMax(int[] nums) {
        long empty = (long) Integer.MIN_VALUE - 1, a = empty, b = empty, c = empty;
        for (int x : nums) {
            if (x == a || x == b || x == c) continue;
            if (x > a) {
                c = b;
                b = a;
                a = x;
            } else if (x > b) {
                c = b;
                b = x;
            } else if (x > c)
                c = x;
        }
        return (int) (c == empty ? a : c);
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
