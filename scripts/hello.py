class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        n=len(nums)
        ans=[]
        for i in range(0,n-2):
            if i>0 and nums[i]==nums[i-1]:
                continue
            target=-nums[i]
            left=i+1
            right=n-1
            while left<right:
                s=nums[left]+nums[right]
                if s<target:
                    left+=1
                elif s>target:
                    right-=1
                else:
                    ans.append([nums[i], nums[left], nums[right]])
                    left+=1
                    right-=1
                    #达到条件后移动指针并去重
                    while  left<right and nums[left]==nums[left-1]:
                        left+=1
                    while left<right and nums[right]==nums[right+1]:
                        right-=1

        return ans

