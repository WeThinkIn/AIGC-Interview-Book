# 456. 132 模式

中等 · 算法 · [原题](https://leetcode.cn/problems/132-pattern/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../455/README.md) · [下一题](../457/README.md)

判断是否存在 i<j<k，使第 i 个值小于第 k 个值且第 k 个值小于第 j 个值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/132-pattern/submissions/764050402/) | 111/111 | 39 ms | 96.88% | 36 MB | 21.13% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逆序维护已经配对的中间值

从右往左扫描，递减栈保存候选右侧数。当前数能作为较大值时，弹出所有更小的栈顶，最后弹出的最大值作为已有合法数对的中间值。

### 为什么成立

每个被弹出的数右侧位置满足要求，且已有更靠左的大值与它配对。只要后续逆序扫描到比这个中间值更小的元素，就得到三个顺序和大小都合法的下标。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

所有比较都是严格不等。一个元素最多入栈和出栈各一次。

### Python 3

```python
class Solution:
    def find132pattern(self, nums):
        stack = []
        middle = float("-inf")
        for x in reversed(nums):
            if x < middle:
                return True
            while stack and stack[-1] < x:
                middle = stack.pop()
            stack.append(x)
        return False
```

## C++ 与 Java 的实现细节

从右往左维护单调栈，被更大值弹出的元素可作为模式中的中间值。之后遇到严格更小的数即可确认三元组。用已扫描的数组尾部作栈，时间 O(n)，额外空间 O(1)，会修改输入。

### C++

```cpp
class Solution {
public:
    bool find132pattern(vector<int>& nums) {
        int mid = INT_MIN, top = nums.size();
        for (int i = (int)nums.size() - 1; i >= 0; i--) {
            int x = nums[i];
            if (x < mid) return true;
            while (top < nums.size() && nums[top] < x)
                mid = nums[top++];
            nums[--top] = x;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean find132pattern(int[] nums) {
        int mid = Integer.MIN_VALUE, top = nums.length;
        for (int i = (int) nums.length - 1; i >= 0; i--) {
            int x = nums[i];
            if (x < mid) return true;
            while (top < nums.length && nums[top] < x)
                mid = nums[top++];
            nums[--top] = x;
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
