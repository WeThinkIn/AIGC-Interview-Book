# 442. 数组中重复的数据

中等 · 算法 · [原题](https://leetcode.cn/problems/find-all-duplicates-in-an-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../441/README.md) · [下一题](../443/README.md)

数组长度为 n，每个值介于一到 n 且最多出现两次，找出全部重复值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-all-duplicates-in-an-array/submissions/764049607/) | 29/29 | 32 ms | 72.73% | 29.6 MB | 18.60% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用对应槽位的正负标记已见值

将数值 v 对应到下标 v−1。首次出现时把该位置变为负数，再遇到负标记就输出 v。

### 为什么成立

不同值有不同标记位置，改变正负不会损坏原数值的绝对值。题设至多出现两次，所以一个重复值只会在第二次出现时入选。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

当前读到的元素可能已经被标记，先取绝对值。该实现会改写输入数组的符号。

### Python 3

```python
class Solution:
    def findDuplicates(self, nums):
        out = []
        for v in nums:
            j = abs(v) - 1
            if nums[j] < 0:
                out.append(j + 1)
            else:
                nums[j] = -nums[j]
        return out
```

## C++ 与 Java 的实现细节

把绝对值 x 对应到下标 x−1。首次出现将相应位置取负，第二次看到负标记就输出。最后恢复全部符号。时间 O(n)，不计返回结果时空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> findDuplicates(vector<int>& nums) {
        vector<int> ans;
        for (int v : nums) {
            int x = abs(v);
            if (nums[x - 1] < 0)
                ans.push_back(x);
            else
                nums[x - 1] *= -1;
        }
        for (int& x : nums)
            x = abs(x);
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> findDuplicates(int[] nums) {
        List<Integer> ans = new ArrayList<>();
        for (int v : nums) {
            int x = Math.abs(v);
            if (nums[x - 1] < 0)
                ans.add(x);
            else
                nums[x - 1] *= -1;
        }
        for (int i = 0; i < nums.length; i++)
            nums[i] = Math.abs(nums[i]);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
