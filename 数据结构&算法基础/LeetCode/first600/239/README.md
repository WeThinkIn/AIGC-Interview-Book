# 239. 滑动窗口最大值

困难 · 算法 · [原题](https://leetcode.cn/problems/sliding-window-maximum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../238/README.md) · [下一题](../240/README.md)

窗口每次向右移动一格，输出每个长度为 k 的窗口中的最大元素。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764027288/) | 53/53 | 185 ms | 58.67% | 34.9 MB | 20.86% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764032574/) | 53/53 | 169 ms | 87.43% | 34.5 MB | 64.08% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用递减队列维护尚可能成为最大值的下标

队首移除过期下标。新元素入队前，从尾部删除所有不大于它的值对应的下标。完整窗口出现后，队首下标给出答案。

### 为什么成立

被删去的旧元素不比新元素大，又会更早离开。未来任何包含旧元素的窗口也包含新元素。每个下标只进队一次、出队至多一次。

时间复杂度为 `O(n)`，辅助空间为 `O(k)`。

### 边界条件

队里要保存下标才能准确判断过期。相等时留下更新的下标，可以避免长等值段撑满队列。

### Python 3 · 基础解

```python
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums: list[int], k: int) -> list[int]:
        candidates = deque()
        values = []
        for i, x in enumerate(nums):
            if candidates and candidates[0] <= i - k:
                candidates.popleft()
            while candidates and nums[candidates[-1]] <= x:
                candidates.pop()
            candidates.append(i)
            if i >= k - 1:
                values.append(nums[candidates[0]])
        return values
```

## 用非递增队列直接保存候选值

新值会淘汰队尾严格比它小的所有数。最旧的元素离开窗口时，只有它和队首相等才需要弹出一个副本。

被淘汰的数更小且更早离开，不可能再成为最大值。队列始终按原顺序保留可能成为最大值的元素，队首就是最大值。

时间为 O(n)，辅助空间为 O(k)。相等的值要保留多份，否则旧副本过期时可能误删新副本。

### Python 3 · 对照解

```python
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums, k):
        if k == 1:
            return nums[:]
        if k == len(nums):
            return [max(nums)]
        window = deque()
        out = []
        for i, x in enumerate(nums):
            if i >= k and window[0] == nums[i - k]:
                window.popleft()
            while window and window[-1] < x:
                window.pop()
            window.append(x)
            if i + 1 >= k:
                out.append(window[0])
        return out
```

## C++ 与 Java 的实现细节

用下标数组模拟双端队列，队尾弹出不大于新元素的旧值，队首删除过期下标。每个下标进出一次，时间 O(n)。为避免循环取模，队列预分配 O(n) 空间。

### C++

```cpp
class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        int n = nums.size(), l = 0, r = 0;
        vector<int> out(n + 1 - k), q(n);
        for (int i = 0; i < n; i++) {
            if (l < r && q[l] <= i - k) l++;
            while (l < r && nums[q[r - 1]] <= nums[i]) r--;
            q[r++] = i;
            if (i + 1 >= k) out[i + 1 - k] = nums[q[l]];
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[] maxSlidingWindow(int[] nums, int k) {
        int n = nums.length, l = 0, r = 0;
        int[] out = new int[n + 1 - k], q = new int[n];
        for (int i = 0; i < n; i++) {
            if (l < r && q[l] <= i - k)
                l++;
            while (l < r && nums[q[r - 1]] <= nums[i]) r--;
            q[r++] = i;
            if (i + 1 >= k)
                out[i + 1 - k] = nums[q[l]];
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
